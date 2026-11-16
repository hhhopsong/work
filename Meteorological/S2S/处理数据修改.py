import os
import glob
import xarray as xr
import pandas as pd
import numpy as np
from collections import defaultdict

# =====================路径配置=====================
nc_dir = r"G:\hljz\data\S2S_processed\ECMWF\TP"
out_dir = r"G:\hljz\data\S2S_final\ECMWF\TP"
tmp_dir = os.path.join(out_dir, "tmp_members")
os.makedirs(out_dir, exist_ok=True)
os.makedirs(tmp_dir, exist_ok=True)

cf_files = sorted(glob.glob(os.path.join(nc_dir, "*_cf.nc")))
pf_files = sorted(glob.glob(os.path.join(nc_dir, "*_pf.nc")))
print(f"cf文件数量：{len(cf_files)}")
print(f"pf扰动容器文件数量：{len(pf_files)}")


def derive_daily_precip(ds):
    """
    双重质控：
        1. 原始累积tp负值置0
        2. step=0（起报当日）日降水直接设为0；step1~46用np.diff计算日降水
        3. 差分结果负值置0
        ✅ 自动兼容cf(4维: time,step,lat,lon) 和 pf(5维: time,number,step,lat,lon)
    """
    tp_raw = ds["tp"]
    # 原始累积降水负值填充为0
    tp_raw = tp_raw.where(tp_raw >= 0.0, 0.0)
    # 读取numpy数组
    tp_np = tp_raw.compute().values
    
    tp_daily_np = np.zeros_like(tp_np)
    # step轴：倒数第3维！不管4维/5维，step永远是倒数第3轴
    step_axis = -3
    tp_daily_np[..., 1:, :, :] = np.diff(tp_np, axis=step_axis)
    # 差分负值置0
    tp_daily_np = np.where(tp_daily_np < 0, 0.0, tp_daily_np)
    # 自动复用原始dims和coords，不要硬编码！解决维度不匹配
    tp_daily = xr.DataArray(
        tp_daily_np,
        dims=tp_raw.dims,
        coords=tp_raw.coords
    )
    tp_daily.attrs["units"] = "mm d**-1"
    tp_daily.attrs["long_name"] = "daily total precipitation"
    ds = ds.assign({"tp_daily": tp_daily})
    ds = ds.drop_vars("tp", errors="ignore")
    return ds

# =========函数1：单hdate+单member，输出一维record格式=========
def process_single_dataset_subset(ds, global_low, global_high):
    """
    返回 ds_out: dims=(record, latitude, longitude)
    coords: valid_time(record), lead_day(record)
    注意：ds里面变量使用 tp_daily（单日降水）
    """
    record_list = []
    da_tp = ds["tp_daily"]
    n_time = da_tp.sizes["time"]
    n_step = da_tp.sizes["step"]

    for it in range(n_time):
        for isp in range(n_step):
            step_td = ds.step.isel(step=isp).values
            lead_day = int(pd.Timedelta(step_td).days)
            if not (global_low <= lead_day <= global_high):
                continue
            da_slice = da_tp.isel(time=it, step=isp).copy()
            vt = ds.valid_time.isel(time=it, step=isp).values
            vt_pd = pd.Timestamp(vt)
            # 筛选valid_time落在每年5‑1 ~9‑30
            year = vt_pd.year
            v_start = pd.Timestamp(f"{year}-03-17")
            v_end = pd.Timestamp(f"{year}-09-30")
            if not (v_start <= vt_pd <= v_end):
                continue
            da_slice = da_slice.drop_vars(["time", "step", "surface"], errors="ignore")
            da_slice = da_slice.expand_dims({"record": [0]})
            da_slice = da_slice.assign_coords(
                valid_time=("record", [vt]),
                lead_day=("record", [lead_day])
            )
            record_list.append(da_slice)
    if len(record_list) == 0:
        print("    !!!该hdate无满足条件样本，返回空数据集")
        return xr.Dataset()
    ds_rec = xr.concat(record_list, dim="record")
    ds_out = xr.Dataset({"tp": ds_rec})
    return ds_out


# =========函数2：全部样本展开为(lead_day,valid_time)之后，执行Table‑1名义时效重构=========
def reorganize_all_nominal_lead(ds_raw_full, nom_lead_list):
    """
    ds_raw_full: (lead_day, valid_time, latitude, longitude)
    nom_lead_list：名义N列表 3‑32
    逻辑：对每个名义N，取real‑lead窗口 [N‑2,N+2]；
          sel自动截断超出原始lead的部分；同一valid_time对现存样本算术平均(skipna=True)
    return ds_nom_out: (nominal_lead, valid_time, latitude, longitude)
    """
    tp_raw = ds_raw_full["tp"]
    out_list = []
    for N in nom_lead_list:
        low = N - 2
        high = N + 2
        print(f"      >>重构名义N={N}, real‑lead窗口 [{low},{high}]")
        da_sub = tp_raw.sel(lead_day=slice(low, high))
        da_stacked = da_sub.stack(sample=["lead_day"])
        count_valid = da_stacked.notnull().sum(dim="sample")
        print(f"          >>样本统计：双样本平均valid数={int((count_valid==2).sum().values)}；单样本直接取用valid数={int((count_valid==1).sum().values)}")
        da_nom = da_stacked.groupby("valid_time").mean(dim="sample", skipna=True)
        da_nom = da_nom.expand_dims({"nominal_lead": [N]})
        out_list.append(da_nom)
    da_nom_all = xr.concat(out_list, dim="nominal_lead")
    ds_nom_out = xr.Dataset({"tp": da_nom_all})
    return ds_nom_out


# =====================主参数配置=====================
GLOBAL_REAL_LEAD_LOW = 1
GLOBAL_REAL_LEAD_HIGH = 32
NOMINAL_LEADS = np.arange(3, 33)

print(f"原始real‑lead数据源范围: [{GLOBAL_REAL_LEAD_LOW}, {GLOBAL_REAL_LEAD_HIGH}]")
print(f"输出nominal_lead名义预报时效范围: {NOMINAL_LEADS[0]} ~ {NOMINAL_LEADS[-1]}")

# =========步骤1：遍历全部cf/pf，每个hdate输出record格式raw=========
member_raw_files = defaultdict(list)

# ----cf控制预报 member=0----
print("\n====处理cf控制预报 member=0====")
for cf_f in cf_files:
    basename_cf = os.path.splitext(os.path.basename(cf_f))[0]
    print(f"  >>cf文件: {os.path.basename(cf_f)}")
    ds_cf_ori = xr.open_dataset(cf_f)
    if "number" in ds_cf_ori.coords:
        ds_cf_ori = ds_cf_ori.drop_vars("number", errors="ignore")

    ds_cf_ori = derive_daily_precip(ds_cf_ori)

    ds_raw_hdate = process_single_dataset_subset(ds_cf_ori, GLOBAL_REAL_LEAD_LOW, GLOBAL_REAL_LEAD_HIGH)
    ds_cf_ori.close()
    if len(ds_raw_hdate.data_vars) == 0:
        continue
    raw_tmp = os.path.join(tmp_dir, f"raw_{basename_cf}_member_0.nc")
    ds_raw_hdate.to_netcdf(raw_tmp)
    member_raw_files[0].append(raw_tmp)
    del ds_raw_hdate

# ----pf容器文件，拆number=1‑10 → member=1‑10----
for pf_f in pf_files:
    basename_pf = os.path.splitext(os.path.basename(pf_f))[0]
    print(f"\n====读取pf容器文件: {os.path.basename(pf_f)}====")
    ds_pf_container = xr.open_dataset(pf_f)
    for num_val in ds_pf_container["number"].values:
        current_member = int(num_val)
        print(f"  >>提取pf内部 number={num_val} → member={current_member}")
        ds_one_member = ds_pf_container.sel(number=num_val)
        if "number" in ds_one_member.coords:
            ds_one_member = ds_one_member.drop_vars("number")

        ds_one_member = derive_daily_precip(ds_one_member)

        ds_raw_hdate = process_single_dataset_subset(ds_one_member, GLOBAL_REAL_LEAD_LOW, GLOBAL_REAL_LEAD_HIGH)
        del ds_one_member
        if len(ds_raw_hdate.data_vars) == 0:
            print(f"    >>member {current_member}：本hdate无有效样本，跳过")
            continue
        raw_tmp = os.path.join(tmp_dir, f"raw_{basename_pf}_member_{current_member}.nc")
        ds_raw_hdate.to_netcdf(raw_tmp)
        member_raw_files[current_member].append(raw_tmp)
        del ds_raw_hdate
    ds_pf_container.close()

# =========步骤2：按member合并全部record样本，展开为(lead_day,valid_time)再做nominal重构=========
member_nom_paths = []
save_raw_full = False
for mid in sorted(member_raw_files.keys()):
    raw_flist = member_raw_files[mid]
    print(f"\n====合并member={mid}，hdate raw文件数量：{len(raw_flist)}====")
    ds_raw_list = [xr.open_dataset(p, chunks={"record": 200}) for p in raw_flist]
    ds_rec_all = xr.concat(ds_raw_list, dim="record")
    for d in ds_raw_list:
        d.close()

    ds_rec_all = ds_rec_all.set_index(record=["valid_time", "lead_day"])
    ds_raw_full = ds_rec_all.unstack("record")
    if save_raw_full:
        rawfull_out = os.path.join(tmp_dir, f"rawfull_member_{mid}.nc")
        ds_raw_full.to_netcdf(rawfull_out)

    ds_nom = reorganize_all_nominal_lead(ds_raw_full, NOMINAL_LEADS)
    ds_nom = ds_nom.expand_dims({"member": [mid]})
    ds_nom = ds_nom.transpose("member", "nominal_lead", "valid_time", "latitude", "longitude")

    nom_tmp = os.path.join(tmp_dir, f"nom_member_{mid}.nc")
    ds_nom.to_netcdf(nom_tmp)
    member_nom_paths.append(nom_tmp)
    del ds_rec_all, ds_raw_full, ds_nom

# =========步骤3：合并全部11个member(cf+pf)，生成集合成员、集合平均成品=========
print("\n====合并全部member nominal数据集====")
ds_nom_list = [xr.open_dataset(p, chunks={"valid_time":100}) for p in member_nom_paths]
ds_all_members = xr.concat(ds_nom_list, dim="member")
for d in ds_nom_list:
    d.close()

ds_ens_mean_11mem = ds_all_members.mean(dim="member", skipna=True)

all_mem_out = os.path.join(out_dir, "ecmwf_allmembers_nominal_3_32_valid0317_0930.nc")
ens11_out = os.path.join(out_dir, "ecmwf_ensmean_11mem_cfpf_nominal_3_32_valid0317_0930.nc")
ds_all_members.to_netcdf(all_mem_out)
ds_ens_mean_11mem.to_netcdf(ens11_out)

print(f"\n✅全部11个集合成员（cf+pf）保存：{all_mem_out}")
print(f"✅集合平均（cf+pf共11成员）保存：{ens11_out}")
print(f"member编号：{ds_all_members.member.values}")
print("member=0:cf控制预报；member=1‑10：pf扰动成员")
print("\n====全部任务完成====")