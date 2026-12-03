#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CMA BCC-CPS-S2Sv2 IRI 历史再预报补下载程序，PyCharm 直接 Run。
依赖：python -m pip install requests numpy xarray netCDF4
无命令行参数，无单独 URL 预探测。

针对 2026-11-26 日志：
- missing 是尚未下载，不是 HTTP 失败；
- W/Q 压力选择器返回 404，改为按 S 日期下载全部气压层并在本地拆分；
- 旧无效 .part/.restart.part 自动改名保留，有效断点可核对前缀后续传；
- PRE 的 missing end section 是服务端非 NetCDF 错误，重试后仍失败则明确记录；
- 对每个任务重新检查磁盘，不依赖旧失败清单来决定完成状态。

保留上版 2008–2019 年每年 4–8 月周一、周四历史 S 日期，8 个变量，
CF/PF、五个气压层和原最终文件名。该范围并非 2023 起报的 hindcast。
不假定所有 PF 气压层或每个 S 坐标都实际有归档数据。
"""
from __future__ import annotations

import concurrent.futures as cf
import html
import json
import os
import random
import re
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta, datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests
import xarray as xr

# =================== PyCharm 配置：填写 KEY 后直接 Run ===================
IRI_KEY = "81f7127ed3800a477b74a47fa45a7f1039573a72fcea85374bf367e187bda53de6341ce84206b4d04bbcce828c60b5b547777340"  # 填自己的 IRI access key；留空时读取 IRI_ACCESS_KEY
SAVE_ROOT = Path("/Volumes/My Passport/s2s")
S_START, S_END = date(2008, 4, 1), date(2019, 8, 31)
MONTHS = (4, 5, 6, 7, 8)
WEEKDAYS = (0, 3)  # 周一、周四；不改变上版日期定义
VARIABLES = ("PRE", "TMAX", "T2M", "U", "V", "W", "Q", "GHT")
MEMBERS = ("CF", "PF")
LEVELS = (200, 500, 700, 850, 925)
MIN_PF_MEMBERS = 3

WORKERS = 80
ATTEMPTS = 3
CONNECT_TIMEOUT = 30
READ_TIMEOUT = 300
MAX_FILE_BYTES = 8 * 1024**3
# 同一变量/成员连续失败达到上限，暂缓该组后续日期；最终记录全部缺项。
# 设为 0 可取消该限制，但服务故障时可能发出大量无效请求。
GROUP_FAILURE_LIMIT = 0
# 完整下载后自动拆分并保留单层文件；原始多层文件成功拆完后删除。
KEEP_ALL_LEVEL_FILES = False
# =====================================================================

IRI_ROOT = ("https://iridl.ldeo.columbia.edu/expert/SOURCES/"
            ".ECMWF/.S2S/.CMA/.BCC-CPS-S2Sv2/.reforecast")
FOLDER = SAVE_ROOT / "CMA_BCC-CPS-S2Sv2_IRI_historical_S"
VAR_PATHS = {
    "PRE": (".sfc_precip/.tp", "tp"),
    "TMAX": (".2m_above_ground/.mx2t6", "mx2t6"),
    "T2M": (".2m_above_ground/.2t", "2t"),
    "U": (".pressure_level_wind/.u", "u"),
    "V": (".pressure_level_wind/.v", "v"),
    "W": (".pressure_level_1/.w", "w"),
    "Q": (".pressure_level_1/.q", "q"),
    "GHT": (".pressure_level_2/.gh", "gh"),
}
PRESSURE_VARS = {"U", "V", "W", "Q", "GHT"}
MAGIC = (b"CDF\x01", b"CDF\x02", b"CDF\x05", b"\x89HDF\r\n\x1a\n")
MONTH_NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
PRINT_LOCK = threading.Lock()
NC_LOCK = threading.RLock()  # netCDF-C/HDF5 调用串行，HTTP 仍并发
TLS = threading.local()
STOP = threading.Event()


@dataclass(frozen=True)
class Bundle:
    day: date
    var: str
    member: str


class Issue(Exception):
    def __init__(self, code, detail, retryable=True):
        super().__init__(detail)
        self.code = code
        self.retryable = retryable


def say(text):
    with PRINT_LOCK:
        print(text, flush=True)


def key_value():
    return IRI_KEY.strip() or os.environ.get("IRI_ACCESS_KEY", "").strip()


def safe_text(text):
    text = str(text)
    key = key_value()
    return text.replace(key, "[REDACTED]") if key else text


def session():
    if not hasattr(TLS, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "CMA-IRI-Archive-Repair/3.0",
                          "Accept-Encoding": "identity"})
        s.cookies.set("__dlauth_id", key_value(),
                      domain=".iridl.ldeo.columbia.edu", path="/", secure=True)
        TLS.session = s
    return TLS.session


def url_for(b):
    branch = ".control" if b.member == "CF" else ".perturbed"
    text = f"0000 {b.day.day:02d} {MONTH_NAMES[b.day.month-1]} {b.day.year}"
    stamp = quote(f"({text})", safe="()")
    # 所有气压层变量都只选 S，不猜 P/P1/P2 或裸 /(500)。
    return f"{IRI_ROOT}/{branch}/{VAR_PATHS[b.var][0]}/S/{stamp}/VALUES/data.nc"


def final_path(b, level=None):
    suffix = f"_{level}hPa" if level is not None else ""
    name = f"CMA_S2Sv2_S{b.day:%Y%m%d}_{b.var}{suffix}_{b.member}.nc"
    return FOLDER / b.member / b.var / str(b.day.year) / name


def raw_path(b):
    if b.var not in PRESSURE_VARS:
        return final_path(b)
    return final_path(b).with_name(
        f"CMA_S2Sv2_S{b.day:%Y%m%d}_{b.var}_ALLLEVELS_{b.member}.nc"
    )


def wanted_levels(b):
    return LEVELS if b.var in PRESSURE_VARS else (None,)


def dates():
    d = S_START
    while d <= S_END:
        if (not MONTHS or d.month in MONTHS) and (
            not WEEKDAYS or d.weekday() in WEEKDAYS
        ):
            yield d
        d += timedelta(days=1)


def quarantine(path, reason):
    if not path.exists():
        return
    moved = path.with_name(path.name + f".saved_{time.time_ns()}_{uuid.uuid4().hex[:6]}")
    path.replace(moved)
    say(f"[SAVED OLD] {moved.name}: {reason}")


def has_magic(path):
    try:
        with path.open("rb") as f:
            return any_magic(f.read(8))
    except OSError:
        return False


def any_magic(data):
    return any(data.startswith(m) for m in MAGIC)


def read_json(path):
    try:
        v = json.loads(path.read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def atomic_json(path, data):
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def preview(data):
    s = data.decode("utf-8", "replace")
    s = re.sub(r"(?is)<script.*?</script>|<style.*?</style>", " ", s)
    s = re.sub(r"(?s)<[^>]*>", " ", s)
    return safe_text(" ".join(html.unescape(s).split()))[:500]


def response_issue(resp, data):
    description = preview(data)
    if "missing end section" in description.lower():
        return Issue("source_grib_error", f"HTTP {resp.status_code}: {description}")
    if resp.status_code in (401, 403):
        return Issue("denied", f"HTTP {resp.status_code}: {description}", False)
    if resp.status_code == 404:
        return Issue("not_found", f"HTTP 404: {description}", False)
    if resp.status_code != 200:
        return Issue("http", f"HTTP {resp.status_code}: {description}")
    return Issue("not_netcdf", f"HTTP 200: {description or 'empty response'}")


def read_head(chunks):
    """从实际下载流读取签名，不发送预检请求。"""
    head = bytearray()
    for chunk in chunks:
        if chunk:
            head.extend(chunk)
        if len(head) >= 8:
            break
    return bytes(head)


def error_body(resp):
    buf = bytearray()
    try:
        for chunk in resp.iter_content(chunk_size=1024):
            buf.extend(chunk[:4096-len(buf)])
            if len(buf) >= 4096:
                break
    except requests.RequestException:
        pass
    return bytes(buf)


def restore_old_parts(target):
    part = Path(str(target) + ".part")
    restart = Path(str(target) + ".restart.part")
    meta = Path(str(part) + ".json")
    # 无签名文件（0、35、1450 字节错误响应等）保留为 .saved_*，不再阻塞。
    if part.exists() and not has_magic(part):
        quarantine(part, "empty or non-NetCDF legacy partial")
        quarantine(meta, "metadata for invalid partial")
    if restart.exists():
        if not has_magic(restart):
            quarantine(restart, "empty or non-NetCDF legacy restart")
        elif not part.exists():
            restart.replace(part)
            quarantine(meta, "metadata not tied to adopted legacy restart")
        else:
            # 两个有签名的旧文件都保留；优先保留较长者进行完整前缀比对。
            if restart.stat().st_size > part.stat().st_size:
                quarantine(part, "shorter legacy partial")
                quarantine(meta, "metadata from different partial")
                restart.replace(part)
            else:
                quarantine(restart, "extra legacy restart")
    if not part.exists():
        quarantine(meta, "orphan partial metadata")
    return part, meta


def parse_range(resp, start):
    raw = resp.headers.get("Content-Range", "")
    m = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", raw.strip(), re.I)
    if not m:
        raise Issue("bad_range", f"Invalid Content-Range: {raw!r}")
    first, last, total = map(int, m.groups())
    if first != start or not first <= last < total:
        raise Issue("bad_range", f"Unexpected Content-Range: {raw!r}")
    return total, last + 1


def transfer_once(target, url):
    """单次真实 GET；支持安全断点。完整传输后原子改名，语义检查在外层完成。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    part, mp = restore_old_parts(target)
    meta = read_json(mp)
    offset = part.stat().st_size if part.exists() else 0
    if offset and meta.get("url") == url and meta.get("complete") is True:
        if meta.get("total") == offset and has_magic(part):
            part.replace(target)
            mp.unlink(missing_ok=True)
            return
    # 有强 ETag 才允许仅核对 64 KiB 重叠；其他情况完整前缀核对。
    etag = str(meta.get("etag") or "")
    use_range = bool(offset and meta.get("url") == url and etag
                     and not etag.startswith("W/"))
    start = max(0, offset - 65536) if use_range else 0
    headers = {"Range": f"bytes={start}-", "If-Range": etag} if use_range else {}
    if offset:
        say(f"[RESUME] {target.name}: {offset:,} B; "
            + ("range + overlap" if use_range else "full prefix comparison"))
    with session().get(url, stream=True, headers=headers,
                       timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)) as resp:
        if resp.status_code == 416 and use_range:
            atomic_json(mp, {"url": url, "complete": False})
            raise Issue("bad_range", "HTTP 416: next GET will compare the full prefix")
        if resp.status_code not in (200, 206):
            raise response_issue(resp, error_body(resp))
        if resp.headers.get("Content-Encoding", "identity").lower() not in ("", "identity"):
            raise Issue("encoding", "Unexpected compressed HTTP response")
        if resp.status_code == 206:
            if not use_range:
                raise Issue("bad_range", "Unsolicited 206 response")
            if resp.headers.get("ETag") != etag:
                # 禁止用不同或未确认版本继续拼接。下一次采用全前缀验证。
                atomic_json(mp, {"url": url, "complete": False})
                raise Issue("bad_range", "Range response lacks matching strong ETag")
            total, expected_end = parse_range(resp, start)
            if meta.get("total") is not None and meta["total"] != total:
                atomic_json(mp, {"url": url, "complete": False})
                raise Issue("bad_range", "Remote size changed; next GET compares full prefix")
            verify_from = start
        else:
            raw = resp.headers.get("Content-Length", "")
            total = int(raw) if raw.isdigit() else None
            expected_end = total
            verify_from = 0
        if total is not None and total > MAX_FILE_BYTES:
            raise Issue("size_limit", f"Remote object too large: {total:,} B", False)
        chunks = iter(resp.iter_content(chunk_size=1024*1024))
        from itertools import chain
        if verify_from == 0:
            head = read_head(chunks)
            if not any_magic(head):
                extra = bytearray(head[:4096])
                for block in chunks:
                    extra.extend(block[:max(0, 4096-len(extra))])
                    if len(extra) >= 4096:
                        break
                raise response_issue(resp, bytes(extra))
            chunks = chain((head,), chunks)
        if total is not None and total < offset:
            # 只有已经确认返回 NetCDF（或可信 Range）才隔离旧文件。
            raise Issue("prefix_changed", "Remote NetCDF shorter than old partial")
        info = {"url": url, "etag": resp.headers.get("ETag"),
                "total": total, "complete": False}
        left = offset - verify_from
        received = verify_from
        old = part.open("rb") if offset else None
        writer = None
        try:
            if old:
                old.seek(verify_from)
            for block in chunks:
                if STOP.is_set():
                    raise Issue("interrupted", "User stopped download", False)
                if not block:
                    continue
                received += len(block)
                if expected_end is not None and received > expected_end:
                    raise Issue("bad_range", "Received more than advertised bytes")
                if received > MAX_FILE_BYTES:
                    raise Issue("size_limit", "File exceeded MAX_FILE_BYTES", False)
                if left:
                    n = min(left, len(block))
                    if old.read(n) != block[:n]:
                        raise Issue("prefix_changed", "Existing partial differs from remote bytes")
                    left -= n
                    block = block[n:]
                if left == 0 and writer is None:
                    atomic_json(mp, info)
                    writer = part.open("ab" if offset else "xb")
                if block:
                    writer.write(block)
            if left or writer is None:
                raise Issue("short_stream", "Response ended before prefix verification")
            writer.flush()
            os.fsync(writer.fileno())
        finally:
            if old:
                old.close()
            if writer:
                writer.close()
        saved = part.stat().st_size
        if saved != received or (expected_end is not None and received != expected_end):
            raise Issue("short_stream", f"Saved={saved}, received={received}, expected={expected_end}")
        if total is not None and saved != total:
            raise Issue("short_stream", f"Incomplete ranged file: {saved}/{total}")
        if saved < 128 or not has_magic(part):
            raise Issue("not_netcdf", f"Invalid file, {saved} bytes")
        # 只有 HTTP 正常完成、长度一致时标记完成；不凭文件头直接提升残缺文件。
        atomic_json(mp, {**info, "total": saved, "complete": True})
    part.replace(target)
    mp.unlink(missing_ok=True)


def transfer(target, url):
    last = None
    for attempt in range(1, ATTEMPTS+1):
        if STOP.is_set():
            raise Issue("interrupted", "User stopped download", False)
        try:
            say(f"[GET {attempt}/{ATTEMPTS}] {url}")
            transfer_once(target, url)
            return
        except Issue as exc:
            last = exc
            if exc.code == "prefix_changed":
                part = Path(str(target) + ".part")
                quarantine(part, str(exc))
                quarantine(Path(str(part) + ".json"), "changed remote")
            if not exc.retryable:
                break
        except requests.exceptions.SSLError as exc:
            last = Issue("ssl", safe_text(exc))
        except requests.RequestException as exc:
            last = Issue("network", safe_text(exc))
        except OSError as exc:
            raise Issue("disk", safe_text(exc), False) from exc
        if attempt < ATTEMPTS:
            pause = min(60, 4*2**(attempt-1)) + random.random()
            say(f"[RETRY] {target.name}: {last.code}: {str(last)[:240]}")
            if STOP.wait(pause):
                raise Issue("interrupted", "User stopped download", False)
    raise last or Issue("unknown", "Download failed", False)


def open_nc(path):
    # 不解包、不自动转换坐标/变量，保持原始值和 NetCDF 元数据。
    return xr.open_dataset(path, decode_cf=False, mask_and_scale=False)


def axis_values(a):
    raw = np.asarray(a.values, dtype=np.float64).reshape(-1)
    return raw * float(a.attrs.get("scale_factor", 1)) + float(a.attrs.get("add_offset", 0))


def field_and_date(ds, b):
    key = VAR_PATHS[b.var][1]
    if key not in ds.data_vars:
        raise Issue("invalid_field", f"Missing {key}; found {list(ds.data_vars)}", False)
    field = ds[key]
    if not field.size:
        raise Issue("invalid_field", "Empty requested variable", False)

    # VALUES 应保留单值 S；如果导出为标量 S 同样支持。
    if "S" not in ds.variables:
        raise Issue("invalid_field", "No S coordinate in NetCDF", False)
    coord = ds["S"]
    if coord.size != 1 or any(d not in field.dims for d in coord.dims):
        raise Issue("invalid_field", f"S selection is not a single date: {coord.shape}", False)
    units = coord.attrs.get("units")
    if not units:
        raise Issue("invalid_field", "S time coordinate has no units", False)
    try:
        decoded = xr.coding.times.decode_cf_datetime(
            axis_values(coord), units, coord.attrs.get("calendar", "standard")
        ).reshape(-1)[0]
        if isinstance(decoded, np.datetime64):
            actual = date.fromisoformat(np.datetime_as_string(decoded, unit="D"))
        else:
            actual = date(int(decoded.year), int(decoded.month), int(decoded.day))
    except (ValueError, TypeError, OverflowError, AttributeError) as exc:
        raise Issue("invalid_field", f"Cannot decode S coordinate: {exc}", False) from exc
    if actual != b.day:
        raise Issue("invalid_field", f"Wrong S date {actual}; expected {b.day}", False)

    member_names = {"m", "member", "members", "ensemble", "number",
                    "realization", "realisation", "ens", "ensemble_member"}
    mdims = []
    for d in field.dims:
        std = str(ds[d].attrs.get("standard_name", "")).lower() if d in ds.variables else ""
        if (d.lower() in member_names or re.fullmatch(r"m\d+", d.lower())
                or std in {"realization", "realisation"}):
            mdims.append(d)
    if b.member == "PF":
        if not mdims:
            raise Issue("invalid_field", f"PF ensemble dimension missing: {field.dims}", False)
        if not any(field.sizes[d] >= MIN_PF_MEMBERS for d in mdims):
            raise Issue("invalid_field", f"PF has fewer than {MIN_PF_MEMBERS} members", False)
    elif any(field.sizes[d] > 1 for d in mdims):
        raise Issue("invalid_field", "CF unexpectedly contains multiple ensemble members", False)

    # Read both ends of the actual field. HTTP length/stream checks handle the
    # transport; these reads catch many truncated or malformed NetCDF files.
    for endpoint in (0, -1):
        _ = field.isel({d: endpoint for d in field.dims}).values
    return field


def pressure_axis(ds, field):
    """Find the real vertical coordinate by its name/units, never hardcode P."""
    candidates = []
    for name, a in ds.variables.items():
        if name == field.name or a.ndim > 1:
            continue
        if a.ndim == 1 and a.dims[0] not in field.dims:
            continue
        u = str(a.attrs.get("units", "")).strip().lower().replace(" ", "")
        n = str(name).lower()
        std = str(a.attrs.get("standard_name", "")).lower()
        pa_units = {"pa", "pascal", "pascals"}
        hpa_units = {"hpa", "hectopascal", "hectopascals", "mb", "mbar",
                     "millibar", "millibars", "millibars"}
        kpa_units = {"kpa", "kilopascal", "kilopascals"}
        physical = u in (pa_units | hpa_units | kpa_units)
        named = bool(re.fullmatch(
            r"(p\d*|plev\d*|pressure(_level)?\d*|level\d*|isobaric(inhpa|inpa)?)", n
        ))
        if not (physical or named or std == "air_pressure"):
            continue
        try:
            values = axis_values(a)
        except (TypeError, ValueError):
            continue
        if not len(values) or not np.isfinite(values).all():
            continue
        if u in pa_units or (not u and n == "isobaricinpa"):
            values = values / 100.0
        elif u in kpa_units:
            values = values * 10.0
        elif u not in hpa_units:
            # For a pressure-named axis without recognised units, do not
            # infer arbitrary physical coordinates. Unlabelled P in IRIDL
            # may contain hPa or Pa; only use the conventional magnitude.
            if u:
                continue
            if np.max(values) > 2000:
                values = values / 100.0
        if np.any(values <= 0) or np.any(values > 1200):
            continue
        dim = a.dims[0] if a.ndim else None
        score = 4*int(physical) + 3*int(std == "air_pressure") + 2*int(named)
        candidates.append((score, str(name), dim, values))
    if not candidates:
        raise Issue("pressure_axis_missing",
                    f"No identifiable pressure coordinate; dimensions={field.dims}", False)
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, name, dim, values = candidates[0]
    for _, other, odim, ovalues in candidates[1:]:
        if odim == dim and np.array_equal(ovalues, values):
            continue
        if dim is not None and odim is None:
            continue
        # Multiple actual vertical axes with incompatible coordinates:
        # do not select one silently.
        if odim is not None and dim is not None and odim != dim:
            raise Issue("pressure_axis_ambiguous",
                        f"Multiple possible pressure coordinates: {name}, {other}", False)
    return name, dim, values


def check_nc(path, b, level=None):
    if not path.is_file() or not has_magic(path):
        return False, "Missing or non-NetCDF file"
    try:
        with NC_LOCK, open_nc(path) as ds:
            field = field_and_date(ds, b)
            if b.var in PRESSURE_VARS:
                name, _, values = pressure_axis(ds, field)
                if level is not None and (
                    len(values) != 1 or not np.isclose(values[0], level, atol=0.05, rtol=0)
                ):
                    return False, f"Wrong {name} coordinate: {values.tolist()}, expected {level}"
        return True, "ok"
    except Exception as exc:
        return False, safe_text(exc)


def recover_target_part(path, b, level):
    # Old per-level parts cannot safely resume from a new ALLLEVELS URL.
    # A known fully completed part can be recovered. Everything else is
    # kept (valid large parts stay on disk), invalid old parts are isolated.
    if path.exists():
        return False
    for suffix in (".part", ".restart.part"):
        part = Path(str(path) + suffix)
        mp = Path(str(part) + ".json")
        if not part.exists():
            continue
        if not has_magic(part):
            quarantine(part, "empty or non-NetCDF old per-level partial")
            quarantine(mp, "invalid old partial metadata")
            continue
        md = read_json(mp)
        if md.get("complete") is True and md.get("total") == part.stat().st_size:
            good, _ = check_nc(part, b, level)
            if good:
                part.replace(path)
                mp.unlink(missing_ok=True)
                return True
    return False


def split_levels(raw, b, requested):
    """Extract levels without interpolation, preserving all S/L/X/Y/M axes."""
    statuses = {}
    with NC_LOCK, open_nc(raw) as ds:
        field = field_and_date(ds, b)
        pname, dim, values = pressure_axis(ds, field)
        say(f"[LEVELS] {b.var}/{b.member} {b.day}: {pname}={values.tolist()} hPa")
        for level in requested:
            matches = np.flatnonzero(np.isclose(values, level, atol=0.05, rtol=0))
            if len(matches) != 1:
                statuses[level] = ("failed", "level_not_archived",
                                   f"{level} hPa unavailable/ambiguous; actual {pname}={values.tolist()}")
                continue
            target = final_path(b, level)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                good, _ = check_nc(target, b, level)
                if good:
                    statuses[level] = ("existing", "existing", "")
                    continue
                quarantine(target, "old single-level file has incorrect content")
            idx = int(matches[0])
            subset = ds.isel({dim: slice(idx, idx+1)}) if dim is not None else ds
            # Remove source backend chunk/shape encoding; retain raw attrs,
            # including _FillValue, scale_factor and add_offset.
            # Shallow copy prevents modifying the open source's metadata.
            subset = subset.copy(deep=False)
            subset.encoding = {}
            for v in subset.variables:
                subset[v].encoding = {}
                if "_FillValue" not in subset[v].attrs:
                    subset[v].encoding["_FillValue"] = None
            tmp = Path(str(target) + ".split.part")
            if tmp.exists():
                quarantine(tmp, "interrupted local split")
            try:
                subset.to_netcdf(tmp)
                good, why = check_nc(tmp, b, level)
                if not good:
                    raise Issue("invalid_split", why, False)
                tmp.replace(target)
                # Old valid partials are no longer needed but are preserved.
                for suffix in (".part", ".restart.part"):
                    old = Path(str(target) + suffix)
                    quarantine(old, "superseded by completed single-level file")
                    quarantine(Path(str(old) + ".json"), "superseded metadata")
                statuses[level] = ("ok", "ok", "")
                say(f"[OK] {target.name}")
            except Exception as exc:
                quarantine(tmp, "failed local split")
                statuses[level] = ("failed", getattr(exc, "code", "split_error"), safe_text(exc))
    return statuses


def record(b, level, status, code, error=""):
    target = final_path(b, level)
    # For pressure jobs the currently downloaded object is an all-levels file.
    pending_raw = Path(str(raw_path(b)) + ".part")
    old_part = Path(str(target) + ".part")
    part_bytes = 0
    for pp in {pending_raw, old_part, Path(str(target) + ".restart.part")}:
        try:
            part_bytes = max(part_bytes, pp.stat().st_size)
        except OSError:
            pass
    return {
        "s": b.day.isoformat(), "var": b.var, "member": b.member,
        "level_hpa": level, "status": status, "type": code,
        "error": safe_text(error)[:2000], "part_bytes": part_bytes,
        "path": str(target), "url": url_for(b),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


SUCCESS = {"ok", "existing", "recovered"}


def process_bundle(b, deferred=False):
    """One date/variable/member. No separate network verification."""
    existing = []
    missing = []
    for level in wanted_levels(b):
        target = final_path(b, level)
        if target.exists():
            good, why = check_nc(target, b, level)
            if good:
                existing.append(record(b, level, "existing", "existing"))
                continue
            if not deferred:
                quarantine(target, f"old file invalid: {why}")
        if not deferred and b.var in PRESSURE_VARS and recover_target_part(target, b, level):
            existing.append(record(b, level, "recovered", "recovered"))
            continue
        missing.append(level)
    if not missing:
        return existing, False
    if deferred or STOP.is_set():
        return existing + [
            record(b, l, "not_downloaded", "deferred", "Group temporarily paused; retry next run")
            for l in missing
        ], False
    try:
        source = raw_path(b)
        if source.exists():
            good, why = check_nc(source, b)
            if not good:
                quarantine(source, f"previous raw object invalid: {why}")
        if not source.exists():
            transfer(source, url_for(b))
        good, why = check_nc(source, b)
        if not good:
            quarantine(source, f"downloaded NetCDF invalid: {why}")
            raise Issue("invalid_field", why, False)
        if b.var not in PRESSURE_VARS:
            say(f"[OK] {source.name}")
            return existing + [record(b, None, "ok", "ok")], True

        statuses = split_levels(source, b, missing)
        results = existing + [record(b, l, *statuses[l]) for l in missing]
        if (not KEEP_ALL_LEVEL_FILES
                and all(r["status"] in SUCCESS for r in results)):
            # Only remove the temporary combined download after every
            # requested output is independently readable and correct.
            source.unlink(missing_ok=True)
        return results, True
    except Exception as exc:
        code = getattr(exc, "code", "unexpected")
        detail = safe_text(exc)
        say(f"[FAILED] {b.var}/{b.member} S={b.day}: {code} | {detail[:400]}")
        return existing + [record(b, l, "failed", code, detail) for l in missing], True


def run_group(var, member, all_dates, previous_failed):
    consecutive = 0
    paused = False
    results = []
    # Try dates with fewer previous failed runs first, so paused groups
    # progress across the whole calendar instead of repeating the same dates.
    ordered_dates = sorted(all_dates, key=lambda d:
                           previous_failed.get((d.isoformat(), var, member), 0))
    for d in ordered_dates:
        b = Bundle(d, var, member)
        rows, attempted = process_bundle(b, deferred=paused or STOP.is_set())
        key = (d.isoformat(), var, member)
        count = previous_failed.get(key, 0)
        failed_attempt = attempted and any(r["status"] not in SUCCESS for r in rows)
        for row in rows:
            row["failed_runs"] = count + int(failed_attempt)
        results.extend(rows)
        if attempted:
            if all(r["status"] in SUCCESS for r in rows):
                consecutive = 0
            else:
                consecutive += 1
        if GROUP_FAILURE_LIMIT and consecutive >= GROUP_FAILURE_LIMIT and not paused:
            paused = True
            say(f"[GROUP PAUSED] {var}/{member}: {consecutive} consecutive "
                "unsuccessful requests; remaining missing dates will be listed as deferred.")
    c = Counter(r["status"] for r in results)
    say(f"[GROUP DONE] {var}/{member}: {dict(c)}")
    return results


def write_report(rows):
    path = FOLDER / "failed_downloads_repair.jsonl"
    tmp = path.with_suffix(".jsonl.writing")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            if row["status"] not in SUCCESS:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path


def main():
    if not key_value():
        raise SystemExit("请在顶部填写 IRI_KEY，或设置 IRI_ACCESS_KEY 环境变量。")
    if S_START > S_END or WORKERS < 1 or ATTEMPTS < 1:
        raise SystemExit("Invalid date / worker / retry settings.")
    if sys.platform == "darwin" and str(SAVE_ROOT).startswith("/Volumes/"):
        disk = Path(*SAVE_ROOT.parts[:3])
        if not disk.is_mount():
            raise SystemExit(f"External disk is not mounted: {disk}")
    if len(VARIABLES) != len(set(VARIABLES)) or len(MEMBERS) != len(set(MEMBERS)):
        raise SystemExit("Duplicate variable/member configuration.")
    FOLDER.mkdir(parents=True, exist_ok=True)
    all_dates = list(dates())
    groups = [(v, m) for v in VARIABLES for m in MEMBERS]
    total = sum(len(wanted_levels(Bundle(S_START, v, m))) for v, m in groups) * len(all_dates)
    # Prioritise the problem variables identified by the new log, then all others.
    priority = {"PRE": 0, "W": 1, "Q": 2}
    groups.sort(key=lambda g: priority.get(g[0], 3))
    say(f"[START] {total:,} final files; IRI direct GET, no preflight")
    say(f"[SCOPE] Historical S {S_START}..{S_END}, months={MONTHS}, weekdays={WEEKDAYS}")
    say("[MODE] All pressure variables: date-only request, then local level split")
    say(f"[OUTPUT] {FOLDER}")
    records = []
    previous_failed = {}
    old_report = FOLDER / "failed_downloads_repair.jsonl"
    if old_report.exists():
        with old_report.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    k = (row["s"], row["var"], row["member"])
                    count = int(row.get("failed_runs", int(row.get("status") == "failed")))
                    previous_failed[k] = max(previous_failed.get(k, 0), count)
                except (ValueError, KeyError, TypeError):
                    continue
    # Separate lock for NetCDF libraries; network downloads run in parallel.
    pool = cf.ThreadPoolExecutor(max_workers=WORKERS)
    pending = {}
    try:
        for var, member in groups:
            pending[pool.submit(run_group, var, member, all_dates, previous_failed)] = (var, member)
        for future in cf.as_completed(pending):
            var, member = pending[future]
            try:
                records.extend(future.result())
            except Exception as exc:
                say(f"[GROUP ERROR] {var}/{member}: {safe_text(exc)}")
                records.extend(run_group_inventory(var, member, all_dates,
                                                  "group_error", safe_text(exc)))
    except KeyboardInterrupt:
        STOP.set()
        say("[INTERRUPTED] Stopping queued work; preserving files.")
        for future in pending:
            future.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        # Rebuild a complete remaining-task report after an interrupted run.
        # Do not mark unprocessed groups as successful.
        accounted = {(r["s"], r["var"], r["member"], r["level_hpa"]) for r in records}
        for var, member in groups:
            for d in all_dates:
                b = Bundle(d, var, member)
                for level in wanted_levels(b):
                    k = (d.isoformat(), var, member, level)
                    if k not in accounted:
                        good, _ = check_nc(final_path(b, level), b, level)
                        records.append(record(b, level,
                                              "existing" if good else "not_downloaded",
                                              "existing" if good else "interrupted"))
        for row in records:
            row.setdefault("failed_runs", previous_failed.get(
                (row["s"], row["var"], row["member"]), 0))
        report_path = write_report(records)
        c = Counter(r["status"] for r in records)
        complete = sum(c[s] for s in SUCCESS)
        say(f"[FINISHED] complete={complete:,}/{total:,}; "
            f"remaining={total-complete:,}; {dict(c)}")
        say(f"[LOG] {report_path}")
    return 0 if all(r["status"] in SUCCESS for r in records) else 2


def run_group_inventory(var, member, all_dates, code, message):
    rows = []
    for day in all_dates:
        b = Bundle(day, var, member)
        for level in wanted_levels(b):
            ok, _ = check_nc(final_path(b, level), b, level)
            rows.append(record(b, level, "existing" if ok else "not_downloaded",
                               "existing" if ok else code, "" if ok else message))
    return rows


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
