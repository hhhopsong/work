
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import t as student_t
from metpy.constants import dry_air_gas_constant as R
from metpy.constants import dry_air_spec_heat_press as cp

from climkit.filter import LanczosFilter
from climkit.masked import masked
from climkit.lonlat_transform import transform


# ============================================================
# 0. 基本设置
# ============================================================

# 使用 Matplotlib 自带英文字体，避免横轴标签显示方块
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

PYFILE = r"/volumes/TiPlus7100/PyFile"
DATA = r"/volumes/TiPlus7100/data"
RAW_DIR = "/Volumes/TiPlus7100/p4/data"

YEAR_START, YEAR_END = 1961, 2022
LEAD = 0


# ============================================================
# 1. 构造逐日 EHCI
# ============================================================

def build_daily_ehci(pyfile, data_dir, threshold_quantile=0.90):
    """
    按原始定义构造 1961–2022 年逐日 EHCI。
    """

    tmax_5day = xr.open_dataarray(
        fr"{pyfile}/p2/data/Tmax_5Day_filt.nc"
    )

    yangtze_shp = (
        fr"{pyfile}/map/self/长江_TP/长江_tp.shp"
    )

    threshold_shp = (
        fr"{pyfile}/map/地图边界数据/"
        "长江区1：25万界线数据集（2002年）/长江区.shp"
    )

    t95 = (
        masked(
            tmax_5day.sel(day=slice('1', '88')),
            threshold_shp
        )
        .mean(dim=['year', 'day'])
        .quantile(threshold_quantile)
    )

    ehd_binary = masked(
        (tmax_5day - t95 > 0).astype(int),
        yangtze_shp
    )

    cn05 = xr.open_dataset(
        fr"{data_dir}/CN05.1/2022/"
        "CN05.1_Tmax_2022_daily_025x025.nc"
    )

    zone_stations = (
        masked(
            (cn05 - cn05 + 1).sel(time='2022-01-01'),
            yangtze_shp
        )
        .sum()['tmax']
        .item()
    )

    if not np.isfinite(zone_stations) or zone_stations <= 0:
        raise ValueError(
            f'长江流域 CN05.1 格点数异常：{zone_stations}'
        )

    ehci_year_day = (
        ehd_binary.sum(
            dim=['lat', 'lon'],
            skipna=True
        ) / zone_stations
    )

    ehci_year_day = ehci_year_day.transpose('year', 'day')

    years = pd.to_numeric(
        ehci_year_day.year.values
    ).astype(int)

    dates = np.concatenate([
        pd.date_range(
            f'{year}-06-04',
            periods=ehci_year_day.sizes['day'],
            freq='D'
        ).values
        for year in years
    ])

    return xr.DataArray(
        np.asarray(ehci_year_day.values).reshape(-1),
        coords={'time': dates},
        dims='time',
        name='EHCI'
    )


# ============================================================
# 2. EHCI 带通滤波
# ============================================================

def filter_ehci_10_90d(ehci):
    """
    逐年进行 Lanczos 带通滤波。

    保持原代码的滤波参数：
    period=[10, 60], nwts=61。
    """

    filtered = []

    years = np.unique(
        pd.DatetimeIndex(ehci.time.values).year
    )

    for year in years:

        yearly = ehci.sel(
            time=slice(
                f'{year}-06-04',
                f'{year}-09-29'
            )
        )

        yearly_bp = LanczosFilter(
            yearly,
            'bandpass',
            period=[10, 60],
            nwts=61
        ).filted()

        filtered.append(yearly_bp)

    return (
        xr.concat(filtered, dim='time')
        .sel(
            time=slice(
                f'{YEAR_START}-07-01',
                f'{YEAR_END}-08-31'
            )
        )
        .dropna('time')
        .rename('EHCI_10_90d')
    )


# ============================================================
# 3. 回归计算
# ============================================================

def regress_field_on_ehci(
    field,
    ehci,
    lag,
    field_name,
    return_pvalue=False
):
    """
    将 field(t + lag) 回归到 EHCI(t)。

    lag < 0 表示场超前 EHCI。
    lag = 0 表示同期回归。
    """

    ehci_dates = pd.DatetimeIndex(
        pd.to_datetime(ehci.time.values)
    )

    field_dates = (
        ehci_dates + pd.Timedelta(days=lag)
    )

    available_dates = pd.DatetimeIndex(
        pd.to_datetime(field.time.values)
    )

    valid_time = (
        available_dates.get_indexer(field_dates) >= 0
    )

    if not valid_time.any():
        raise ValueError(
            f'{field_name} 与 EHCI 在 lag={lag} d '
            '下没有共同样本。'
        )

    ehci_used = ehci.isel(time=valid_time)

    paired_ehci_dates = ehci_dates[valid_time]
    paired_field_dates = field_dates[valid_time]

    field_used = (
        field.sel(time=paired_field_dates)
        .assign_coords(
            time=('time', paired_ehci_dates.values)
        )
    )

    valid = field_used.notnull()

    field_valid = field_used.where(valid)

    index_valid = (
        xr.broadcast(ehci_used, field_used)[0]
        .where(valid)
    )

    n_valid = valid.sum('time')

    field_anom = (
        field_valid
        - field_valid.mean('time', skipna=True)
    )

    index_anom = (
        index_valid
        - index_valid.mean('time', skipna=True)
    )

    numerator = (
        field_anom * index_anom
    ).sum('time', skipna=True)

    denominator = (
        index_anom ** 2
    ).sum('time', skipna=True)

    valid_reg = (
        (n_valid >= 2)
        & (denominator > 0)
    )

    slope = (
        numerator / denominator.where(valid_reg, 1)
    ).where(valid_reg)

    print(
        f'{field_name}: '
        f'n={ehci_used.sizes["time"]}, '
        f'lag={lag} d'
    )

    if not return_pvalue:
        return slope

    # 保留原来的显著性检验功能
    field_ss = (
        field_anom ** 2
    ).sum('time', skipna=True)

    corr_denominator = np.sqrt(
        field_ss * denominator
    )

    valid_corr = (
        valid_reg
        & (field_ss > 0)
        & (corr_denominator > 0)
    )

    r_value = xr.where(
        valid_corr,
        numerator / corr_denominator.where(valid_corr, 1),
        0
    ).clip(-1, 1)

    valid_test = (
        valid_corr
        & (n_valid > 2)
        & (np.abs(r_value) < 1)
    )

    t_value = (
        r_value
        * np.sqrt(
            (n_valid - 2).where(valid_test, 0)
            / (1 - r_value ** 2).where(valid_test, 1)
        )
    )

    p_value = xr.apply_ufunc(
        lambda t_, df_: 2 * student_t.sf(np.abs(t_), df_),
        t_value,
        n_valid - 2,
        dask='parallelized',
        output_dtypes=[float]
    ).where(valid_test)

    return slope, p_value


# ============================================================
# 4. 读取指定变量
# ============================================================

def get_first_var(ds, candidates, label):

    for name in candidates:
        if name in ds.data_vars:
            print(f'{label}: 使用变量 {name}')
            return ds[name]

    raise KeyError(
        f'未找到 {label}，候选变量为 {candidates}，'
        f'实际变量为 {list(ds.data_vars)}'
    )


# ============================================================
# 5. 逐日温度收支方程
# ============================================================

def calc_daily_temperature_budget(
    t_da,
    u_da,
    v_da,
    omega_da
):
    """
    计算逐日温度方程各项，单位 K/s。

    dT/dt = ADV + VER + Q

    ADV = -(u*dT/dx + v*dT/dy)

    VER = omega * [
        R*T/(cp*p) - dT/dp
    ]

    Q = dT/dt - ADV - VER

    保留原来的中心差分及 NumPy 向量化实现。
    """

    t_da, u_da, v_da, omega_da = [
        da.transpose(
            'time', 'level', 'lat', 'lon'
        ).load()
        for da in (
            t_da,
            u_da,
            v_da,
            omega_da
        )
    ]

    times = t_da.time.values

    levels = t_da.level.values.astype(float)
    lats = t_da.lat.values.astype(float)
    lons = t_da.lon.values.astype(float)

    t_values = np.asarray(
        t_da.values,
        dtype=float
    )

    u_values = np.asarray(
        u_da.values,
        dtype=float
    )

    v_values = np.asarray(
        v_da.values,
        dtype=float
    )

    omega_values = np.asarray(
        omega_da.values,
        dtype=float
    )

    p_pa = levels * 100.0

    earth_radius = 6_371_000.0

    dlon = np.deg2rad(
        np.gradient(lons)
    )[None, None, None, :]

    dlat = np.deg2rad(
        np.gradient(lats)
    )[None, None, :, None]

    dx = (
        earth_radius
        * np.cos(
            np.deg2rad(lats)
        )[None, None, :, None]
        * dlon
    )

    dy = earth_radius * dlat

    # 水平温度梯度
    dtdx = (
        np.gradient(t_values, axis=-1) / dx
    )

    dtdy = (
        np.gradient(t_values, axis=-2) / dy
    )

    # 水平温度平流
    adv_arr = -(
        u_values * dtdx
        + v_values * dtdy
    )

    # 局地温度倾向
    time_seconds = (
        (times - times[0])
        / np.timedelta64(1, 's')
    )

    dtdt_arr = np.gradient(
        t_values,
        time_seconds,
        axis=0
    )

    # 垂直温度梯度
    dtdp = np.gradient(
        t_values,
        p_pa,
        axis=1
    )

    sigma = (
        R.magnitude * t_values
        / (
            cp.magnitude
            * p_pa[None, :, None, None]
        )
        - dtdp
    )

    # 垂直运动贡献
    ver_arr = omega_values * sigma

    # 非绝热加热残差
    q_arr = (
        dtdt_arr
        - adv_arr
        - ver_arr
    )

    coords = {
        'time': times,
        'level': levels,
        'lat': lats,
        'lon': lons
    }

    return xr.Dataset(
        {
            'adv_T': (
                ('time', 'level', 'lat', 'lon'),
                adv_arr
            ),
            'ver': (
                ('time', 'level', 'lat', 'lon'),
                ver_arr
            ),
            'Q': (
                ('time', 'level', 'lat', 'lon'),
                q_arr
            )
        },
        coords=coords
    )


# ============================================================
# 6. 经度转换与数据计算
# ============================================================

def to_lon180(da):
    """
    将经度统一到 -180~180 度，并排序。
    """

    if float(da.lon.max()) > 180:

        try:
            da = transform(
                da, 'lon', '360->180'
            )

        except Exception:
            da = da.assign_coords(
                lon=((da.lon + 180) % 360) - 180
            )

    return da.sortby('lon').sortby('lat')


def materialize(da):

    if hasattr(da.data, 'compute'):
        return da.compute()

    return da


def region_mean_scalar(da, shp_path):
    """
    对长江流域内格点取平均。
    """

    da = to_lon180(da).sortby('lat')

    return float(
        masked(da, shp_path)
        .mean(
            dim=('lat', 'lon'),
            skipna=True
        )
        .values
    )


# ============================================================
# 7. EHCI 计算
# ============================================================

EHCI = filter_ehci_10_90d(
    build_daily_ehci(PYFILE, DATA)
)

RAW = xr.open_dataset(
    f'{RAW_DIR}/ERA5_CPC_daily_ano_all_years_MJJAS_1961_2022.nc',
    chunks='auto'
)


# ============================================================
# 8. 温度收支所需层次
# ============================================================

AVAILABLE_LEVELS = np.asarray(
    RAW.level.values
)

missing_budget_levels = [
    level
    for level in (850, 925)
    if level not in AVAILABLE_LEVELS
]

if missing_budget_levels:

    raise ValueError(
        f'温度诊断缺少层次 '
        f'{missing_budget_levels} hPa，'
        f'数据层次为：'
        f'{AVAILABLE_LEVELS.tolist()}'
    )

BUDGET_LEVELS = [
    int(level)
    for level in AVAILABLE_LEVELS
    if 200 <= level <= 1000
]

print(
    f'温度方程计算层次：{BUDGET_LEVELS}'
)


# ============================================================
# 9. 选择计算日期
# ============================================================

ehci_dates = pd.DatetimeIndex(
    pd.to_datetime(EHCI.time.values)
)

budget_dates = ehci_dates.union(
    ehci_dates - pd.Timedelta(days=1)
)

budget_dates = budget_dates.union(
    ehci_dates + pd.Timedelta(days=1)
).sort_values()


def select_budget_domain(da):
    """
    保留原来的时间、层次和空间范围。
    """

    da = da.sortby('lat').sortby('lon')

    return da.sel(
        level=BUDGET_LEVELS,
        time=budget_dates,
        lat=slice(-10, 70),
        lon=slice(50, 170)
    )


# ============================================================
# 10. 读取温度与风场
# ============================================================

t_raw = select_budget_domain(
    get_first_var(
        RAW, ['t_ano', 't'], '温度'
    )
)

u_raw = select_budget_domain(
    get_first_var(
        RAW, ['u_ano', 'u'], '纬向风'
    )
)

v_raw = select_budget_domain(
    get_first_var(
        RAW, ['v_ano', 'v'], '经向风'
    )
)

w_raw = select_budget_domain(
    get_first_var(
        RAW,
        ['w_ano', 'omega_ano', 'w', 'omega'],
        '垂直速度'
    )
)


# ============================================================
# 11. 计算温度收支
# ============================================================

budget = calc_daily_temperature_budget(
    t_raw,
    u_raw,
    v_raw,
    w_raw
)


# ============================================================
# 12. 850–925 hPa 平均及 EHCI 同期回归
# ============================================================

budget_reg = {}

for name, title in [
    ('adv_T', 'horizontal advection'),
    ('ver', 'vertical motion'),
    ('Q', 'diabatic heating')
]:

    # 850 和 925 hPa 两层等权平均
    # K/s -> K/day
    field = (
        budget[name]
        .sel(level=[850, 925])
        .mean('level')
        * 86400.0
    )

    budget_reg[name] = materialize(
        to_lon180(
            regress_field_on_ehci(
                field,
                EHCI,
                LEAD,
                title
            )
        )
    )


# ============================================================
# 13. 长江流域区域平均
# ============================================================

yangtze_shp = (
    fr'{PYFILE}/map/self/长江_TP/长江_tp.shp'
)

bar_values = [
    region_mean_scalar(
        budget_reg[name],
        yangtze_shp
    )
    for name in (
        'adv_T',
        'ver',
        'Q'
    )
]

print(
    '\n850–925 hPa 平均的长江流域 '
    'EHCI 同期回归温度收支（K/day）：'
)

for label, value in zip(
    [
        '水平平流',
        '垂直运动',
        '非绝热加热'
    ],
    bar_values
):
    print(f'{label}: {value:.6f}')


# ============================================================
# 14. 绘图：只保留 (a) 柱状图
# ============================================================

fig, ax_bar = plt.subplots(
    figsize=(5.4, 4.1),
    dpi=150
)

fig.subplots_adjust(
    left=0.16,
    right=0.96,
    bottom=0.18,
    top=0.88
)

# 边框
for spine in ax_bar.spines.values():
    spine.set_linewidth(1.2)

# 正值红色，负值蓝色
bar_colors = [
    '#d95f5f' if value >= 0 else '#4c78a8'
    for value in bar_values
]

x_positions = np.arange(3)

# 绘制柱状图
ax_bar.bar(
    x_positions,
    bar_values,
    width=0.55,
    color=bar_colors,
    edgecolor='black',
    linewidth=0.7,
    zorder=2
)

# 零值参考线
ax_bar.axhline(
    0,
    color='black',
    linewidth=0.7,
    zorder=3
)

# 水平辅助线
ax_bar.grid(
    axis='y',
    linestyle='--',
    linewidth=0.5,
    alpha=0.7,
    zorder=0
)

# 保持原来的对称纵坐标范围
bar_limit = max(
    0.1,
    np.ceil(
        max(abs(value) for value in bar_values)
        * 1.25 * 10
    ) / 10
)

ax_bar.set_ylim(
    -bar_limit,
    bar_limit
)

# ============================================================
# 关键修复：横轴使用纯 ASCII 英文字母
# 不使用中文标签，避免 Times New Roman 缺字导致方框
# ============================================================

ax_bar.set_xticks(x_positions)

ax_bar.set_xticklabels(
    ['Adv.', 'Vert.', 'Diab.'],
    fontfamily='DejaVu Sans',
    fontsize=11
)

# 纵轴
ax_bar.set_ylabel(
    r'K day$^{-1}$',
    fontsize=11
)

# 标题
ax_bar.set_title(
    '(a) 850-925 hPa Yangtze-basin mean',
    loc='left',
    fontsize=11,
    pad=12
)

# 刻度样式
ax_bar.tick_params(
    axis='x',
    which='major',
    length=4,
    width=0.8,
    labelsize=11
)

ax_bar.tick_params(
    axis='y',
    which='major',
    length=4,
    width=0.8,
    labelsize=10
)

# ============================================================
# 15. 保存图片
# ============================================================

output_base = Path(
    fr'{PYFILE}/p6/pic/'
    'JJA_EHCI_850-925mean_temperature_budget_reg'
)

output_base.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    f'{output_base}.pdf',
    bbox_inches='tight',
    facecolor='white'
)

plt.savefig(
    f'{output_base}.png',
    bbox_inches='tight',
    dpi=600,
    facecolor='white'
)

plt.show()