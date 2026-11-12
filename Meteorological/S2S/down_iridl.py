#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
IRIDL ECMWF S2S Reforecast downloader

功能对齐这两个 ECMWF API 脚本：
1. down_s2s_ec_rf_tp.py
   - EC-Reforecast/TP
   - stream=enfh
   - TP, surface
   - odd-day realtime dates
   - hdate 回溯 20 年
   - CF + PF
   - PF member 1-10
   - step = 0/120/240/360/480/600/720 小时

2. down_s2s_ec_rf_u.py
   - EC-Reforecast/U,V,W,Q,GHT
   - stream=enfh
   - pressure level: 200/500/850 hPa
   - odd-day realtime dates
   - hdate 回溯 20 年
   - CF + PF
   - PF member 1-10
   - step = 0/24/48/.../720 小时

下载方式：
- 不使用 ECMWFDataServer。
- 生成 IRIDL data.nc URL。
- 通过 Motrix / aria2 JSON-RPC 提交下载任务。

重要说明：
ECMWF API 的 step 单位是小时；
IRIDL ECMWF S2S 的 L 维通常是 lead day。
因此：
- 120 小时 -> L=5
- 720 小时 -> L=30
这个脚本会保留原始 STEP_HOURS 配置，并自动转换为 IRIDL L。
"""

import json
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote

import requests


# ============================================================
# 1. IRI access key
# ============================================================

# 请在下面的双引号内粘贴 IRI Data Library 的访问密钥，两个脚本共用此处配置。
# 这是 IRI Data Library key，不是 ECMWF/CDS API token。
# 请勿把填有真实密钥的 Python 文件发送给别人或上传至公共代码仓库。
IRI_ACCESS_KEY = ""

# ============================================================
# 2. 日期与总开关
# ============================================================

# 和原两个脚本保持一致：2025-06-01 到 2025-09-30，只取奇数日。
START_DATE = datetime(2023, 4, 1)
END_DATE = datetime(2023, 8, 31)

# EC 通常是回溯 20 年。
PAST_YEARS = 20

# 已存在非空文件是否跳过。
SKIP_EXISTING = True

# 第一次调试建议 True；批量提交建议 False。
TEST_BEFORE_SEND = False

# 只打印任务与 URL，不提交 Motrix。
DRY_RUN = False

# 这里只是“提交到 Motrix”的并发数，不是实际下载并发数。
# 真正同时下几个文件由 MOTRIX_MAX_QUEUE_TASKS 控制。
SUBMIT_WORKERS = 4

THROTTLE_SECONDS = 0
MAX_SEND_RETRIES = 2

# IRIDL 下载输出。data.nc 表示 NetCDF。
IRI_OUTPUT_NAME = "data.nc"
OUTPUT_SUFFIX = ".nc"


# ============================================================
# 3. Motrix / aria2 RPC 配置
# ============================================================

MOTRIX_RPC_URL = "http://localhost:16800/jsonrpc"
MOTRIX_RPC_SECRET = ""

# True：每个文件下载到自己的 CF/PF 目录。
USE_TASK_DIR = True

# 如果 USE_TASK_DIR=False，会使用这个目录。
DEFAULT_MOTRIX_DOWNLOAD_DIR = r"/Volumes/My Passport/s2s"

# 单连接被 IRIDL 限速在 13-16 KiB/s；实测 16 并发可达约 83 KiB/s（6 倍），
# 32 反而回落，所以固定用 16。
ARIA2_SPLIT = "4"
ARIA2_MAX_CONNECTION = "4"

# ============================================================
# 3.1 Motrix / aria2 队列限速配置
# ============================================================

# Motrix / aria2 当前 active + waiting 任务数达到这个数时，暂停提交新任务。
# IRIDL 单连接速度有限，靠“同时下多个文件”提速。
MOTRIX_MAX_QUEUE_TASKS = 8

# 队列满了以后，每隔多少秒检查一次。
MOTRIX_QUEUE_CHECK_INTERVAL_SECONDS = 15

# 查询 waiting 队列时最多取多少个任务。
MOTRIX_WAITING_QUERY_LIMIT = 1000

# 查询 Motrix 队列失败时：
# True  = 等待并重试；
# False = 抛出错误，让任务进入重试逻辑。
WAIT_IF_MOTRIX_QUERY_FAILED = True



# ============================================================
# 4. 和原脚本保持一致的数据配置
# ============================================================

BASE_ROOT = r"/Volumes/My Passport/s2s"

# 原 reforecast 脚本 PF 成员为 1-10。
PF_SPLIT_MEMBERS = False
PF_MEMBERS = list(range(1, 11))

# 是否按 hdate（历史年份）分块。
# True ：把 20 年按 HDATE_BLOCK_YEARS 年一块，默认 5 年一块 → 4 个文件；
#        每块约 6.8 MB，IRIDL 十几秒到半分钟出首字节，比 20 年打包（27 MB）快得多。
# False：20 年打包成一个文件，实测 90 秒都拿不到首字节。
SPLIT_HDATE = True

# 每块包含多少个历史年份。
# 注意：IRIDL 对单个 netcdf 输出有硬性体积上限，实测 1 年（0.34M 点 / 1.36 MB）可以，
# 2 年（0.68M 点 / 2.7 MB）就返回 "too large for netcdf file"。
# 所以这个值实际只能是 1；留成参数只是方便以后换到更小网格时再调。
HDATE_BLOCK_YEARS = 1

# 0-45 天逐日（46 个时效）。IRIDL 内部按变量换算成 L / LA。
TP_STEP_HOURS = list(range(0, 1081, 24))
ATM_STEP_HOURS = list(range(0, 1081, 24))
# mx2t6 是过去 6 小时的 2m 最高气温；step=0 没有完整的前 6 小时区间。
TMAX_STEP_HOURS = list(range(6, 1081, 6))

# 针对新变量，按时效切成小块，并将 PF 成员分别保存，减小 NetCDF 请求体积。
LEAD_BLOCK_SIZES = {"PRE": 8, "TMAX": 12}

# 如果 IRIDL 的该变量目录不同，可在此直接调整路径。
IRIDL_TMAX_PATH = ".2m_above_ground/.mx2t6"

# 原 ECMWF API area 是 N/W/S/E。
TP_AREA_NWSE = (90, -180, -30, 180)
ATM_AREA_NWSE = (90, -180, -30, 180)

PRESSURE_LEVELS = [200, 500, 850, 925]

# IRIDL 变量路径（CY49 结构，control 用独立目录名）。
VARIABLE_PATHS = {
    "TP_NEW": ".sfc_precip/.tp",  # 旧名称，保留兼容
    "PRE": ".sfc_precip/.tp",     # 新名称，与 TP_NEW 指向同一变量
    "TMAX": IRIDL_TMAX_PATH,
    "T2M": ".2m_above_ground/.2t",
    "U": ".pressure_level_u/.u",
    "V": ".pressure_level_v/.v",
    "W": ".pressure_level_w/.w",
    "Q": ".pressure_level_q/.q",
    "GHT": ".pressure_level_gh/.gh",
}

# CY49 reforecast 的 perturbed 分支和 control 用同一套独立目录名（已实测）。
PERTURBED_VARIABLE_PATHS = dict(VARIABLE_PATHS)

# 变量 -> 时效轴名（2m 气温是日平均，用 LA；其它瞬时，用 L）
LEAD_AXIS = {"T2M": "LA"}


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    variable_path: str
    basepath: str
    area_nwse: Tuple[float, float, float, float]
    step_hours: Sequence[int]
    pressure_levels: Optional[Sequence[int]] = None
    enabled: bool = True
    perturbed_variable_path: Optional[str] = None
    lead_axis: str = "L"


def _make_dataset(var: str, interval: bool = False) -> DatasetConfig:
    return DatasetConfig(
        name=var,
        variable_path=VARIABLE_PATHS[var],
        perturbed_variable_path=PERTURBED_VARIABLE_PATHS[var],
        basepath=os.path.join(BASE_ROOT, "tp_new" if var == "TP_NEW" else var),
        area_nwse=ATM_AREA_NWSE,
        step_hours=(
            TMAX_STEP_HOURS if var == "TMAX"
            else TP_STEP_HOURS if var in ("PRE", "TP_NEW")
            else ATM_STEP_HOURS
        ),
        pressure_levels=None if interval else PRESSURE_LEVELS,
        lead_axis=LEAD_AXIS.get(var, "L"),
    )


AVAILABLE_DATASETS = {name: _make_dataset(name, interval=(name in {"PRE", "TP_NEW", "TMAX", "T2M"}))
                      for name in VARIABLE_PATHS}

DATASETS: List[DatasetConfig] = [
    _make_dataset("PRE", interval=True),
    _make_dataset("TMAX", interval=True),
    _make_dataset("T2M", interval=True),
    *[_make_dataset(v) for v in ["U", "V", "W", "Q", "GHT"]],
]


# ============================================================
# 5. 通用工具函数
# ============================================================

print_lock = threading.Lock()

# 保证“检查 Motrix 队列 + 提交 addUri”串行执行，避免并发 worker 抢跑。
motrix_submit_lock = threading.Lock()


def log(msg: str):
    with print_lock:
        print(msg, flush=True)


def parse_iri_key(text: str) -> str:
    text = text.strip().strip('"').strip()

    if not text:
        raise RuntimeError("IRI_ACCESS_KEY 为空：请打开 down_iridl.py，在文件开头 IRI_ACCESS_KEY = \"\" 中填入 IRI Data Library 密钥。")

    if text.startswith("{"):
        data = json.loads(text)

        if data.get("status") not in (None, "Active"):
            raise RuntimeError(f"IRI key 状态不是 Active：{data}")

        if "key" not in data:
            raise RuntimeError(f"JSON 中没有 key 字段：{data}")

        return data["key"].strip()

    return text


def mask_key(key: str, keep: int = 8) -> str:
    if len(key) <= keep * 2:
        return "***"
    return f"{key[:keep]}...{key[-keep:]}"


def iri_value(value) -> str:
    """
    IRIDL URL 中的取值写成括号形式再 URL encode：
    例如：
    (0000 01 Jun 2025) -> %280000%2001%20Jun%202025%29
    """
    return quote(f"({value})", safe="")


def format_lon(lon: float) -> str:
    lon = float(lon)
    if lon >= 0:
        return f"{lon:g}E"
    return f"{abs(lon):g}W"


def format_lat(lat: float) -> str:
    lat = float(lat)
    if lat >= 0:
        return f"{lat:g}N"
    return f"{abs(lat):g}S"


def format_iri_start_time(dt: datetime) -> str:
    # 和原 down_iridl.py 一样：0000 01 Jun 2025
    return dt.strftime("%H%M %d %b %Y")


def daterange_odd_days(start_dt: datetime, end_dt: datetime) -> Iterable[datetime]:
    cur = start_dt
    while cur <= end_dt:
        if cur.day % 2 == 1:
            yield cur
        cur += timedelta(days=1)


def step_hours_to_lead_days(step_hours: Sequence[int]) -> List[float]:
    """ECMWF step (hours) -> IRIDL lead (days); 6h steps are quarter-days."""
    lead_days = []
    for h in step_hours:
        if int(h) % 6 != 0:
            raise RuntimeError(f"step={h} 小时不是 6 小时的整数倍。")
        lead_days.append(int(h) / 24.0)
    return list(dict.fromkeys(lead_days))


def build_dimension_selector(
    dim_name: str,
    mode: str,
    value=None,
    values: Optional[Sequence] = None,
    min_value=None,
    max_value=None,
) -> str:
    mode = mode.upper()

    if mode == "VALUE":
        if value is None:
            raise RuntimeError(f"{dim_name} 使用 VALUE 模式，但 value 为空。")
        return f"{dim_name}/{iri_value(value)}/VALUE/"

    if mode == "VALUES":
        if not values:
            raise RuntimeError(f"{dim_name} 使用 VALUES 模式，但 values 为空。")
        encoded = "/".join(iri_value(v) for v in values)
        return f"{dim_name}/{encoded}/VALUES/"

    if mode == "RANGE":
        if min_value is None or max_value is None:
            raise RuntimeError(f"{dim_name} 使用 RANGE 模式，但 min_value 或 max_value 为空。")
        return f"{dim_name}/{iri_value(min_value)}/{iri_value(max_value)}/RANGE/"

    raise RuntimeError(f"{dim_name} 的 mode 不支持：{mode}")


def build_start_selector(realtime_dt: datetime) -> str:
    return build_dimension_selector("S", "VALUE", value=format_iri_start_time(realtime_dt))


def step_hours_to_lead_values(step_hours: Sequence[int], axis: str) -> List[float]:
    """
    ECMWF step 小时 -> IRIDL 时效。
    - L  （含 6 小时时效）：6/12/18/24h -> 0.25/0.5/0.75/1.0d
    - LA （日平均）：0/24/.../1080 -> 0.5/1.5/.../45.5
    """
    lead_values: List[float] = []
    for h in step_hours:
        if int(h) % 6 != 0:
            raise RuntimeError(f"step={h} 小时不是 6 小时的整数倍。")
        day = int(h) / 24.0
        lead_values.append(day + 0.5 if axis == "LA" else day)
    return list(dict.fromkeys(lead_values))


def build_lead_selector(step_hours: Sequence[int], axis: str = "L") -> str:
    values = step_hours_to_lead_values(step_hours, axis)
    return build_dimension_selector(axis, "VALUES", values=values)


def hdate_pairs(realtime_dt: datetime) -> List[Tuple[int, int]]:
    """
    返回过去 20 年的 [(month_index, year), ...]。
    month_index = (year - 1960) * 12 + (month - 1)
    """
    month = realtime_dt.month
    return [
        ((year - 1960) * 12 + (month - 1), year)
        for year in range(realtime_dt.year - PAST_YEARS, realtime_dt.year)
    ]


def hdate_blocks(realtime_dt: datetime) -> List[List[int]]:
    """按 HDATE_BLOCK_YEARS 把 20 年切成若干块，返回 [[2005..2009], ...]。"""
    years = [year for _, year in hdate_pairs(realtime_dt)]
    size = max(1, HDATE_BLOCK_YEARS)
    return [years[i:i + size] for i in range(0, len(years), size)]


def build_hdate_selector(
    realtime_dt: datetime, hdate_years: Optional[Sequence[int]] = None
) -> str:
    """
    不传年份 → 20 年全部；传年份列表 → 只取这些年（分块模式）。
    """
    if hdate_years is not None:
        indices = [(y - 1960) * 12 + (realtime_dt.month - 1) for y in hdate_years]
        if len(indices) == 1:
            return build_dimension_selector("hdate", "VALUE", value=indices[0])
        return build_dimension_selector("hdate", "VALUES", values=indices)

    indices = [idx for idx, _ in hdate_pairs(realtime_dt)]
    return build_dimension_selector("hdate", "VALUES", values=indices)


def build_member_selector(member: Optional[int] = None) -> str:
    if member is not None:
        return build_dimension_selector("M", "VALUE", value=member)

    return build_dimension_selector(
        "M",
        "RANGE",
        min_value=min(PF_MEMBERS),
        max_value=max(PF_MEMBERS),
    )


def build_pressure_selector(levels: Optional[Sequence[int]]) -> str:
    if not levels:
        return ""

    clean_levels = list(dict.fromkeys(int(x) for x in levels))

    if len(clean_levels) == 1:
        return build_dimension_selector("P", "VALUE", value=clean_levels[0])

    return build_dimension_selector("P", "VALUES", values=clean_levels)


def area_to_lat_lon(area_nwse: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    # ECMWF area: N/W/S/E -> IRIDL: Y south..north, X west..east
    north, west, south, east = area_nwse
    return south, north, west, east


def build_area_selector(area_nwse: Tuple[float, float, float, float]) -> str:
    lat_min, lat_max, lon_min, lon_max = area_to_lat_lon(area_nwse)

    x_selector = build_dimension_selector(
        "X",
        "RANGE",
        min_value=format_lon(lon_min),
        max_value=format_lon(lon_max),
    )
    y_selector = build_dimension_selector(
        "Y",
        "RANGE",
        min_value=format_lat(lat_min),
        max_value=format_lat(lat_max),
    )

    return x_selector + y_selector


def build_output_dir(cfg: DatasetConfig, kind: str) -> str:
    subdir = "CF" if kind == "cf" else "PF"
    return os.path.join(cfg.basepath, subdir)


def build_output_file(
    cfg: DatasetConfig,
    kind: str,
    realtime_dt: datetime,
    member: Optional[int] = None,
    hdate_label: Optional[str] = None,
) -> str:
    ymd = realtime_dt.strftime("%Y-%m-%d")
    member_suffix = f"_n{member}" if member is not None else ""
    hdate_suffix = f"_h{hdate_label}" if hdate_label else ""
    return f"{cfg.name}_{kind.upper()}_{ymd}{member_suffix}{hdate_suffix}{OUTPUT_SUFFIX}"


def append_error(line: str):
    try:
        Path(BASE_ROOT).mkdir(parents=True, exist_ok=True)
        with open(os.path.join(BASE_ROOT, "error_log_iridl_reforecast.txt"), "a", encoding="utf-8") as f:
            f.write(line.rstrip() + "\n")
    except Exception:
        pass


# ============================================================
# 6. URL 构造
# ============================================================

def build_ecmwf_s2s_reforecast_iridl_url(
    cfg: DatasetConfig,
    kind: str,
    realtime_dt: datetime,
    member: Optional[int] = None,
    hdate_years: Optional[Sequence[int]] = None,
) -> str:
    """
    构造 IRIDL S2S reforecast URL。

    hdate_years 不为空时，只请求这些年份（分块模式）。
    """
    if kind not in {"cf", "pf"}:
        raise RuntimeError(f"kind 不支持：{kind}")

    ensemble_path = "control" if kind == "cf" else "perturbed"
    variable_path = (
        cfg.perturbed_variable_path or cfg.variable_path
    ).strip("/") if kind == "pf" else cfg.variable_path.strip("/")

    base_url = (
        "https://iridl.ldeo.columbia.edu/"
        "SOURCES/.ECMWF/.S2S/.ECMF/.CY49/"
        f".reforecast/.{ensemble_path}/{variable_path}/"
    )

    selectors = [
        build_start_selector(realtime_dt),
        build_lead_selector(cfg.step_hours, cfg.lead_axis),
        build_hdate_selector(realtime_dt, hdate_years=hdate_years),
    ]

    if kind == "pf":
        selectors.append(build_member_selector(member=member))

    selectors.append(build_pressure_selector(cfg.pressure_levels))
    selectors.append(build_area_selector(cfg.area_nwse))

    return base_url + "".join(selectors) + IRI_OUTPUT_NAME


# ============================================================
# 7. IRIDL 测试与 Motrix 提交
# ============================================================

def test_iri_url_before_motrix(url: str, key: str) -> bool:
    log("\n正在测试 IRI URL 是否可访问 ...")

    with requests.Session() as session:
        session.cookies.set(
            "__dlauth_id",
            key,
            domain="iridl.ldeo.columbia.edu",
            path="/",
        )

        response = session.get(
            url,
            stream=True,
            timeout=30,
            allow_redirects=True,
        )

        try:
            log("Test final URL: " + response.url)
            log("Test status: " + str(response.status_code))
            log("Test Content-Type: " + str(response.headers.get("Content-Type")))

            content_type = response.headers.get("Content-Type", "").lower()

            if "text/html" in content_type:
                html = response.text
                with open("debug_iri_before_motrix.html", "w", encoding="utf-8", errors="ignore") as f:
                    f.write(html)
                log("\n测试失败：返回的是 HTML，不是 NetCDF。已保存 debug_iri_before_motrix.html。")
                log("\nHTML 前 800 字：")
                log(html[:800])
                return False

            if response.status_code >= 400:
                log(f"\n测试失败：HTTP {response.status_code}")
                return False

            log("测试通过：认证和 URL 看起来可用。")
            return True
        finally:
            response.close()



def aria2_rpc_call(method: str, params=None, timeout: int = 15):
    """
    调用 Motrix / aria2 JSON-RPC。
    """
    if params is None:
        params = []

    if MOTRIX_RPC_SECRET:
        rpc_params = [f"token:{MOTRIX_RPC_SECRET}"] + params
    else:
        rpc_params = params

    payload = {
        "jsonrpc": "2.0",
        "id": f"aria2-{method}-{int(time.time() * 1000)}",
        "method": method,
        "params": rpc_params,
    }

    response = requests.post(MOTRIX_RPC_URL, json=payload, timeout=timeout)
    response.raise_for_status()

    result = response.json()
    if "error" in result:
        raise RuntimeError(
            f"aria2 RPC 调用失败：{method}\n"
            + json.dumps(result, ensure_ascii=False, indent=2)
        )

    return result.get("result")


def get_motrix_active_waiting_count():
    """
    返回 Motrix / aria2 当前 active + waiting 任务数量。

    只统计：
    - active：正在下载
    - waiting：等待下载

    不统计 stopped/completed，避免已完成任务影响判断。
    """
    active = aria2_rpc_call("aria2.tellActive", params=[])
    waiting = aria2_rpc_call(
        "aria2.tellWaiting",
        params=[0, MOTRIX_WAITING_QUERY_LIMIT],
    )

    active_count = len(active or [])
    waiting_count = len(waiting or [])
    total_count = active_count + waiting_count

    return total_count, active_count, waiting_count


def wait_for_motrix_capacity(who: str):
    """
    如果 Motrix / aria2 active + waiting 已达到 MOTRIX_MAX_QUEUE_TASKS，
    就暂停提交新任务，直到队列数量降下来。
    """
    while True:
        try:
            total_count, active_count, waiting_count = get_motrix_active_waiting_count()
        except Exception as e:
            msg = (
                f"[{who}] ⚠️ 查询 Motrix 队列失败：{e}\n"
                f"[{who}] Motrix RPC URL={MOTRIX_RPC_URL}"
            )

            if not WAIT_IF_MOTRIX_QUERY_FAILED:
                raise RuntimeError(msg)

            log(
                msg
                + f"\n[{who}] {MOTRIX_QUEUE_CHECK_INTERVAL_SECONDS} 秒后重试。"
            )
            time.sleep(MOTRIX_QUEUE_CHECK_INTERVAL_SECONDS)
            continue

        if total_count < MOTRIX_MAX_QUEUE_TASKS:
            log(
                f"[{who}] ✅ Motrix 队列可提交："
                f"active={active_count}, waiting={waiting_count}, "
                f"total={total_count}/{MOTRIX_MAX_QUEUE_TASKS}"
            )
            return

        log(
            f"[{who}] ⏸ Motrix 队列已满，暂停提交："
            f"active={active_count}, waiting={waiting_count}, "
            f"total={total_count}/{MOTRIX_MAX_QUEUE_TASKS}。"
            f"{MOTRIX_QUEUE_CHECK_INTERVAL_SECONDS} 秒后再检查。"
        )

        time.sleep(MOTRIX_QUEUE_CHECK_INTERVAL_SECONDS)

def send_to_motrix(url: str, key: str, output_file: str, output_dir: str):
    options = {
        "out": output_file,
        "header": [
            f"Cookie: __dlauth_id={key}",
        ],
        "split": ARIA2_SPLIT,
        "max-connection-per-server": ARIA2_MAX_CONNECTION,
        "continue": "true",
        "auto-file-renaming": "false",
        "allow-overwrite": "true",
    }

    if USE_TASK_DIR:
        options["dir"] = output_dir
    elif DEFAULT_MOTRIX_DOWNLOAD_DIR:
        options["dir"] = DEFAULT_MOTRIX_DOWNLOAD_DIR

    if MOTRIX_RPC_SECRET:
        params = [
            f"token:{MOTRIX_RPC_SECRET}",
            [url],
            options,
        ]
    else:
        params = [
            [url],
            options,
        ]

    payload = {
        "jsonrpc": "2.0",
        "id": f"iridl-ecmwf-s2s-reforecast-{output_file}",
        "method": "aria2.addUri",
        "params": params,
    }

    response = requests.post(
        MOTRIX_RPC_URL,
        json=payload,
        timeout=15,
    )

    response.raise_for_status()
    result = response.json()

    if "error" in result:
        raise RuntimeError(
            "Motrix / aria2 返回错误：\n"
            + json.dumps(result, ensure_ascii=False, indent=2)
        )

    return result.get("result")


@dataclass(frozen=True)
class DownloadTask:
    dataset: str
    kind: str
    realtime_date: str
    step_hours: Sequence[int]
    lead_days: Sequence[float]
    output_dir: str
    output_file: str
    url: str


# ============================================================
# 8. 任务生成与执行
# ============================================================

def ensure_download_volume() -> None:
    """Mac 上避免移动硬盘未挂载时把文件误写到系统磁盘。"""
    if sys.platform == "darwin":
        volume = "/Volumes/My Passport"
        if not os.path.ismount(volume):
            raise RuntimeError(
                f"移动硬盘尚未挂载：{volume}。请连接硬盘后重试，"
                "避免写到 Mac 本机磁盘。"
            )


def build_all_tasks() -> List[DownloadTask]:
    tasks: List[DownloadTask] = []

    for cfg in DATASETS:
        if not cfg.enabled:
            continue

        block_size = LEAD_BLOCK_SIZES.get(cfg.name)
        if block_size:
            lead_blocks = [
                list(cfg.step_hours[i:i + block_size])
                for i in range(0, len(cfg.step_hours), block_size)
            ]
        else:
            lead_blocks = [list(cfg.step_hours)]

        for reforecast_dt in daterange_odd_days(START_DATE, END_DATE):
            hdate_groups: List[Optional[List[int]]] = (
                hdate_blocks(reforecast_dt) if SPLIT_HDATE else [None]
            )

            for kind in ["cf", "pf"]:
                split_pf = PF_SPLIT_MEMBERS or cfg.name in {"PRE", "TMAX"}
                members: Sequence[Optional[int]] = (
                    PF_MEMBERS if kind == "pf" and split_pf else [None]
                )

                for member in members:
                    for years in hdate_groups:
                        label = (
                            str(years[0]) if len(years) == 1
                            else f"{years[0]}-{years[-1]}"
                        ) if years else None

                        for leads in lead_blocks:
                            # 使用 dataclass 副本，确保 URL 仅包含本次分块的时效。
                            chunk_cfg = replace(cfg, step_hours=leads)
                            output_dir = build_output_dir(cfg, kind)
                            output_file = build_output_file(
                                cfg, kind, reforecast_dt,
                                member=member, hdate_label=label
                            )
                            if len(lead_blocks) > 1:
                                stem = output_file[:-len(OUTPUT_SUFFIX)]
                                output_file = (
                                    f"{stem}_s{leads[0]}-{leads[-1]}h{OUTPUT_SUFFIX}"
                                )

                            url = build_ecmwf_s2s_reforecast_iridl_url(
                                chunk_cfg, kind, reforecast_dt,
                                member=member, hdate_years=years
                            )
                            tasks.append(
                                DownloadTask(
                                    dataset=cfg.name,
                                    kind=kind,
                                    realtime_date=reforecast_dt.strftime("%Y-%m-%d"),
                                    step_hours=leads,
                                    lead_days=step_hours_to_lead_days(leads),
                                    output_dir=output_dir,
                                    output_file=output_file,
                                    url=url,
                                )
                            )
    return tasks


_INFLIGHT_CACHE = {"ts": 0.0, "stems": set()}
INFLIGHT_CACHE_SECONDS = 20


def get_inflight_stems() -> set:
    """Motrix 里正在下载/排队中的文件名（不含扩展名），20 秒缓存一次。"""
    now = time.time()
    if now - _INFLIGHT_CACHE["ts"] < INFLIGHT_CACHE_SECONDS:
        return _INFLIGHT_CACHE["stems"]

    stems = set()
    try:
        tasks = aria2_rpc_call("aria2.tellActive", params=[]) or []
        tasks += aria2_rpc_call("aria2.tellWaiting", params=[0, 1000]) or []
        for task in tasks:
            for f in task.get("files", []):
                p = f.get("path") or ""
                if p:
                    stems.add(os.path.splitext(os.path.basename(p))[0])
    except Exception:
        pass

    _INFLIGHT_CACHE.update(ts=now, stems=stems)
    return stems


def should_skip_task(task: DownloadTask) -> bool:
    """跨通道去重：同名 .nc 或 .grib 已存在（或正在下载）就跳过。

    ECDS 通道下 .grib，IRIDL 通道下 .nc；两条通道按相反顺序推进，
    谁先到谁下，另一条通道看到另外一种格式即跳过，从而真正分工。
    """
    if not SKIP_EXISTING:
        return False

    stem = os.path.splitext(task.output_file)[0]
    for ext in (".nc", ".grib"):
        path = os.path.join(task.output_dir, stem + ext)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return True
    if not DRY_RUN and stem in get_inflight_stems():
        return True
    return False


def submit_one_task(task: DownloadTask, key: str, who: str) -> bool:
    target = os.path.join(task.output_dir, task.output_file)

    if should_skip_task(task):
        log(f"[{who}] ✅ Exists, skip: {target}")
        return True

    os.makedirs(task.output_dir, exist_ok=True)

    log("\n" + "=" * 90)
    log(
        f"[{who}] 准备提交：{task.dataset} {task.kind.upper()} "
        f"Rt={task.realtime_date} -> {task.output_file}"
    )
    log(f"[{who}] 原 ECMWF step hours：{'/'.join(str(x) for x in task.step_hours)}")
    log(f"[{who}] IRIDL L lead days：{'/'.join(str(x) for x in task.lead_days)}")
    log(f"[{who}] 输出目录：{task.output_dir}")
    log(f"[{who}] IRI key：{mask_key(key)}")
    log(f"[{who}] URL：{task.url}")

    if DRY_RUN:
        log(f"[{who}] DRY_RUN=True，仅打印不提交。")
        return True

    if TEST_BEFORE_SEND:
        ok = test_iri_url_before_motrix(task.url, key)
        if not ok:
            raise RuntimeError("IRI URL 测试没有通过，暂不发送给 Motrix。")

    last_error = None
    for attempt in range(1, MAX_SEND_RETRIES + 1):
        try:
            # 关键：提交到 Motrix 前先检查下载器队列。
            # 使用锁把“检查队列 + addUri 提交”串行化，避免多个 worker 同时提交导致超过限制。
            with motrix_submit_lock:
                wait_for_motrix_capacity(who)
                gid = send_to_motrix(task.url, key, task.output_file, task.output_dir)

            log(f"[{who}] ✅ 已提交到 Motrix，GID={gid}")
            return True
        except requests.exceptions.ConnectionError as e:
            last_error = e
            log(
                f"[{who}] ❌ 无法连接 Motrix RPC (try {attempt}/{MAX_SEND_RETRIES})。"
                "请确认 Motrix 已打开且 RPC 已启用。"
            )
        except Exception as e:
            last_error = e
            log(f"[{who}] ❌ 提交失败 (try {attempt}/{MAX_SEND_RETRIES})：{e}")

        time.sleep(THROTTLE_SECONDS + attempt)

    append_error(f"{task.dataset} {task.kind.upper()} Rt:{task.realtime_date}: {last_error}")
    return False


def worker_run(worker_id: int, key: str, task_queue: queue.Queue):
    who = f"worker-{worker_id}"
    log(f"[{who}] 🚀 Worker started.")

    while True:
        task = task_queue.get()
        try:
            if task is None:
                return
            submit_one_task(task, key, who)
            time.sleep(THROTTLE_SECONDS)
        except Exception as e:
            log(f"[{who}] ❌ Unexpected error：{e}")
        finally:
            task_queue.task_done()


def main():
    key = parse_iri_key(IRI_ACCESS_KEY) if not DRY_RUN else ""
    if not DRY_RUN:
        ensure_download_volume()
    all_tasks = build_all_tasks()

    enabled_names = [cfg.name for cfg in DATASETS if cfg.enabled]

    log("当前下载配置：")
    log("模式：ECMWF S2S Reforecast via IRIDL -> Motrix/aria2")
    log(f"日期范围：{START_DATE.strftime('%Y-%m-%d')} 到 {END_DATE.strftime('%Y-%m-%d')}，仅奇数日")
    log(f"变量：{'/'.join(enabled_names)}")
    log(f"TP 原 step hours：{'/'.join(str(x) for x in TP_STEP_HOURS)}")
    log(f"TP IRIDL L days：{'/'.join(str(x) for x in step_hours_to_lead_days(TP_STEP_HOURS))}")
    log(f"ATM 原 step hours：{'/'.join(str(x) for x in ATM_STEP_HOURS)}")
    log(f"ATM IRIDL L days：{'/'.join(str(x) for x in step_hours_to_lead_days(ATM_STEP_HOURS))}")
    log(f"PF members：{min(PF_MEMBERS)} 到 {max(PF_MEMBERS)}，split={PF_SPLIT_MEMBERS}")
    log(f"任务总数：{len(all_tasks)}")
    log(f"DRY_RUN={DRY_RUN}, TEST_BEFORE_SEND={TEST_BEFORE_SEND}, SKIP_EXISTING={SKIP_EXISTING}")
    log(f"Motrix 队列限制：active + waiting < {MOTRIX_MAX_QUEUE_TASKS} 才继续提交，检查间隔 {MOTRIX_QUEUE_CHECK_INTERVAL_SECONDS} 秒")

    task_queue: queue.Queue = queue.Queue()

    threads = []
    for i in range(1, SUBMIT_WORKERS + 1):
        t = threading.Thread(target=worker_run, args=(i, key, task_queue), daemon=True)
        threads.append(t)
        t.start()

    for task in all_tasks:
        task_queue.put(task)

    task_queue.join()

    for _ in threads:
        task_queue.put(None)

    task_queue.join()

    for t in threads:
        t.join()

    log("\n🎉 All IRIDL ECMWF S2S Reforecast tasks submitted.")


if __name__ == "__main__":
    main()
