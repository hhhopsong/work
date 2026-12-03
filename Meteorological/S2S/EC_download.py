#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ECMWF S2S CY48 reforecast downloader (Python 3.10+).
Install: pip install requests tqdm netCDF4
Run:    export IRI_ACCESS_KEY='your_key'
        python3 ECMWF_CY48_complete.py
Probe:  python3 ECMWF_CY48_complete.py --max-dates 1 --probe-only

CF other than TMAX keeps the original all-hdate download layout.
CF TMAX and every PF variable are downloaded one hdate year per file.
Default hdate years for CY48 in 2023: 2003..2022 (20 years).
PF keeps all 10 perturbed M members in each yearly file.
Pressure variables U/V/W/Q/GHT: one NetCDF per pressure level.
The original download workers, failure reports and validation are retained.
Downloads are written directly to .nc, without persistent partial files.
Every retry starts from byte zero. Interrupted transfers are invalidated
until the full response has been received and synchronized to disk.
"""
import argparse
import concurrent.futures as futures
import json
import random
import os
import re
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from threading import Lock
from urllib.parse import quote

import requests
from netCDF4 import Dataset, num2date
from tqdm import tqdm

ACCESS_KEY = os.environ.get("IRI_ACCESS_KEY", "81f7127ed3800a477b74a47fa45a7f1039573a72fcea85374bf367e187bda53de6341ce84206b4d04bbcce828c60b5b547777340").strip()
OUTPUT = Path("/Volumes/My Passport/s2s")
START, END = date(2023, 1, 1), date(2023, 12, 31)
WORKERS, PROBE_WORKERS = 500, 10
LEVELS = (200, 500, 700, 850, 925)
MEMBERS = ("CF", "PF")
HINDCAST_START, HINDCAST_END = 2003, 2022
MIN_PF_MEMBERS = 10
VAR_PATHS = {
    # "PRE": (".sfc_precip/.tp", "tp"),
    "TMAX": (".surface_6hrly/.mx2t6", "mx2t6"),
    # "T2M": (".2m_above_ground/.2t", "2t"),
    # "U": (".pressure_level_u/.u", "u"),
    # "V": (".pressure_level_v/.v", "v"),
    # "W": (".pressure_level_w/.w", "w"),
    # "Q": (".pressure_level_q/.q", "q"),
    # "GHT": (".pressure_level_gh/.gh", "gh"),
}
PRESSURE_VARS = {"U", "V", "W", "Q", "GHT"}
ROOT = "https://iridl.ldeo.columbia.edu"
ROOTS = (ROOT + "/SOURCES/.ECMWF/.S2S/.ECMF/.CY48/.reforecast",
         ROOT + "/expert/SOURCES/.ECMWF/.S2S/.ECMF/.CY48/.reforecast")
MAGIC = (b"CDF\x01", b"CDF\x02", b"CDF\x05", b"\x89HDF\r\n\x1a\n")
# Slow IRI responses need longer read timeout than the original script.
RETRIES = 8
CONNECT_TIMEOUT = 30
READ_TIMEOUT = 300
PROBE_CONNECT_TIMEOUT = 20
PROBE_READ_TIMEOUT = 90
MAX_BACKOFF = 120

LOCK = Lock()
NC_LOCK = Lock()


@dataclass(frozen=True)
class Task:
    day: date
    var: str
    member: str
    level: int | None
    path: Path
    hindcast_year: int | None = None


@dataclass(frozen=True)
class Template:
    base: str
    op: str
    date_style: int


def say(message):
    with LOCK:
        tqdm.write(message)


def dates(start, end):
    while start <= end:
        if start.weekday() in (0, 3):
            yield start
        start += timedelta(days=1)


def stamps(day):
    mon = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")[day.month - 1]
    return (f"0000 {day.day:02d} {mon} {day.year}",
            f"0000 {day.day} {mon} {day.year}",
            f"{day.day:02d} {mon} {day.year}",
            f"00 {day.day:02d} {mon} {day.year}",
            f"00:00 {day.day:02d} {mon} {day.year}")


def is_yearly(var, member):
    """Only CF TMAX and all PF variables are split by reforecast year."""
    return member == "PF" or (member == "CF" and var == "TMAX")


def filename(root, day, var, member, level=None, hindcast_year=None):
    suffix = f"_{level}hPa" if level is not None else ""
    year_suffix = f"_hdate{hindcast_year}" if hindcast_year is not None else ""
    name = (f"ECMWF_S2S_RFC_CY48_{day:%Y%m%d}_"
            f"{var}{suffix}_{member}{year_suffix}.nc")
    return root / "CY48" / member / var / name


def endpoint(template, task):
    s = quote(f"({stamps(task.day)[template.date_style]})", safe="()")
    url = f"{template.base}/S/{s}/{template.op}"
    if task.hindcast_year is not None:
        # Actual IRIDL server-side hdate selection, not merely a filename.
        # VALUES retains a length-one hdate coordinate for verification.
        url += f"/hdate/({task.hindcast_year})/VALUES"
    if task.level is not None:
        url += f"/P/({task.level})/VALUES"
    return url + "/data.nc"


def sess_new():
    s = requests.Session()
    s.headers.update({"User-Agent": "ECMWF-CY48-no-resume/6.0",
                      "Accept-Encoding": "identity"})
    s.cookies.set("__dlauth_id", ACCESS_KEY,
                  domain="iridl.ldeo.columbia.edu", path="/")
    return s


def check_auth(r):
    if r.status_code in (401, 403) or any(
        x in r.url.lower() for x in ("/auth/login", "/auth/sign", "/signin", "/login?")
    ):
        raise RuntimeError("IRI authorization failed")


def read_json(path):
    try:
        v = json.loads(path.read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def decoded_hdate_year(axis):
    """Decode a single IRIDL hdate coordinate into the historical year."""
    if axis.size != 1:
        return None
    try:
        value = float(axis[:].flat[0])
        units = str(getattr(axis, "units", "")).strip().lower()
        if units.startswith("months since"):
            match = re.search(r"months since\s+(\d{4})(?:-(\d{1,2}))?", units)
            if not match or abs(value - round(value)) > 1e-3:
                return None
            base_year = int(match.group(1))
            base_month = int(match.group(2) or 1)
            return base_year + (base_month - 1 + round(value)) // 12
        if units.startswith("years since"):
            match = re.search(r"years since\s+(\d{4})", units)
            return (int(match.group(1)) + round(value)) if match else None
        if " since " in units:
            dt = num2date(value, units=units,
                          calendar=getattr(axis, "calendar", "standard"))
            return int(dt.year)
        # Some NetCDF writers store the calendar year directly.
        if 1800 <= value <= 2200 and abs(value - round(value)) < 1e-3:
            return round(value)
    except (TypeError, ValueError, OverflowError, AttributeError):
        pass
    return None


def nc_info(path, var, member, expected_hdate=None):
    """Return pressure levels, or None for wrong/missing/incomplete data."""
    try:
        if not path.is_file() or path.stat().st_size < 128:
            return None
        with path.open("rb") as f:
            head = f.read(8)
        if not any(head.startswith(m) for m in MAGIC):
            return None
        with NC_LOCK, Dataset(str(path), "r") as ds:
            key = VAR_PATHS[var][1]
            if key not in ds.variables:
                return None
            field = ds.variables[key]
            if field.size == 0:
                return None
            if member == "PF":
                if "M" not in field.dimensions or "M" not in ds.dimensions:
                    return None
                if len(ds.dimensions["M"]) < MIN_PF_MEMBERS:
                    return None  # Reject single-member/incomplete PF extracts.
            if expected_hdate is not None:
                if ("hdate" not in field.dimensions
                        or "hdate" not in ds.dimensions
                        or "hdate" not in ds.variables
                        or len(ds.dimensions["hdate"]) != 1):
                    return None  # A whole-20-year file is NOT a yearly file.
                if decoded_hdate_year(ds.variables["hdate"]) != expected_hdate:
                    return None
            if var not in PRESSURE_VARS:
                return set()
            for axis_name in ("P", "pressure", "plev", "level"):
                if axis_name in ds.variables:
                    axis = ds.variables[axis_name]
                    units = str(getattr(axis, "units", "")).lower()
                    found = set()
                    for item in axis[:].flat:
                        try:
                            x = float(item)
                            if units in ("pa", "pascal", "pascals") or x > 2000:
                                x /= 100
                            found.add(round(x))
                        except (TypeError, ValueError):
                            pass
                    return found or None
            return None
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return None


def already_done(task, old_levels=frozenset()):
    # Only the unchanged CF whole-year files may reuse legacy combined levels.
    if (task.hindcast_year is None and task.level is not None
            and task.level in old_levels):
        return True
    present = nc_info(task.path, task.var, task.member, task.hindcast_year)
    if present is None:
        return False
    return task.level is None or present == {task.level}


def template_bases(var, member):
    branch = ".control" if member == "CF" else ".perturbed"
    return [f"{root}/{branch}/{VAR_PATHS[var][0]}" for root in ROOTS]


def cache_group_key(group):
    """Year-split groups use separately validated URL templates."""
    var, member = group
    suffix = "/hdate_yearly_v1" if is_yearly(var, member) else ""
    return f"CY48/{var}/{member}{suffix}"


def verified_cached_template(group, cached):
    """Trust only a template that was previously validated for this exact group."""
    if not isinstance(cached, dict):
        return None
    try:
        t = Template(cached["base"], cached["op"], int(cached["date_style"]))
        if (t.base in template_bases(*group)
                and t.op in ("VALUE", "VALUES")
                and 0 <= t.date_style < 5):
            return t
    except (KeyError, ValueError, TypeError):
        pass
    return None


def probe_url(session, url):
    try:
        with session.get(url, stream=True,
                         headers={"Range": "bytes=0-511"},
                         timeout=(PROBE_CONNECT_TIMEOUT, PROBE_READ_TIMEOUT)) as resp:
            check_auth(resp)
            if resp.status_code not in (200, 206):
                return False, f"HTTP {resp.status_code}"
            head = next(resp.iter_content(chunk_size=512), b"")
            if any(head.startswith(m) for m in MAGIC):
                return True, "OK"
            return False, f"not NetCDF ({head[:45]!r})"
    except requests.RequestException as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:100]}"


def discover(group, day_list, cache, args):
    var, member = group
    candidates = []
    bs = template_bases(var, member)
    if isinstance(cache, dict):
        try:
            saved = Template(cache["base"], cache["op"],
                             int(cache["date_style"]))
            if saved.base in bs and saved.op in ("VALUE", "VALUES") \
                    and 0 <= saved.date_style < 5:
                candidates.append(saved)
        except (KeyError, TypeError, ValueError):
            pass
    for base in bs:
        for style in range(5):
            for op in ("VALUE", "VALUES"):
                t = Template(base, op, style)
                if t not in candidates:
                    candidates.append(t)

    test_days = list(dict.fromkeys(
        [day_list[0], day_list[len(day_list) // 2], day_list[-1]]))
    begun = time.monotonic()
    tried = 0
    last_error = "No attempts"
    with sess_new() as s:
        for t in candidates:
            for d in test_days:
                if tried >= args.probe_limit or time.monotonic() - begun >= args.probe_budget:
                    return group, None, f"probe budget exceeded: {tried}; {last_error}"
                test = Task(d, var, member,
                            500 if var in PRESSURE_VARS else None,
                            Path("probe.nc"),
                            args.hindcast_start if is_yearly(var, member) else None)
                url = endpoint(t, test)
                tried += 1
                if args.verbose_probes:
                    say("[PROBE] " + url)
                try:
                    ok, note = probe_url(s, url)
                except RuntimeError as exc:
                    return group, None, str(exc)
                last_error = note
                if ok:
                    return group, t, None
    return group, None, f"all URLs invalid: tried={tried}; last={last_error}"


class DownloadValidationError(ValueError):
    """The HTTP response is not a valid complete NetCDF download."""


def response_length(response):
    """Return the advertised number of bytes, or None if not supplied."""
    value = response.headers.get("Content-Length", "").strip()
    if not value:
        return None
    if not value.isdigit():
        raise DownloadValidationError(f"Invalid Content-Length: {value!r}")
    return int(value)


def fetch(task, template, byte_bar, show_urls=False):
    """
    Download directly to the final .nc path, with no resume files.

    While the response is being received, the first eight bytes are zeros.
    This makes an unfinished .nc fail the normal NetCDF signature check,
    even if the process is forcibly terminated. The real signature is
    restored only after all received bytes have been checked and fsynced.

    A failed attempt removes only the .nc file that it opened for writing.
    Each subsequent attempt requests the entire remote object from byte zero.
    Existing valid .nc files are skipped; legacy partial files are ignored.
    """
    if already_done(task):
        return "skipped", str(task.path)

    url = endpoint(template, task)
    if show_urls:
        say("[URL] " + url)

    for attempt in range(1, RETRIES + 1):
        touched = False
        completed = False
        retry_error = None

        try:
            task.path.parent.mkdir(parents=True, exist_ok=True)

            with sess_new() as session:
                with session.get(
                    url,
                    stream=True,
                    timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
                ) as response:
                    check_auth(response)

                    if response.status_code in (408, 429, 500, 502, 503, 504):
                        raise requests.RequestException(
                            f"HTTP {response.status_code}"
                        )

                    # A complete download must start at byte zero.
                    # No Range or If-Range headers are sent by this function.
                    if response.status_code != 200:
                        raise DownloadValidationError(
                            f"Expected HTTP 200; got HTTP {response.status_code}"
                        )

                    encoding = response.headers.get(
                        "Content-Encoding", "identity"
                    ).strip().lower()
                    if encoding not in ("", "identity"):
                        raise DownloadValidationError(
                            f"Unexpected Content-Encoding={encoding!r}"
                        )

                    total = response_length(response)
                    if total is not None and total < 128:
                        raise DownloadValidationError(
                            f"Response is too small for NetCDF: {total} bytes"
                        )

                    chunks = response.iter_content(chunk_size=1024 * 1024)
                    first = bytearray()
                    for block in chunks:
                        if block:
                            first.extend(block)
                        if len(first) >= 8:
                            break

                    if len(first) < 8 or not any(
                        first.startswith(magic) for magic in MAGIC
                    ):
                        raise DownloadValidationError(
                            "Server returned non-NetCDF or an incomplete header"
                        )

                    signature = bytes(first[:8])
                    received = len(first)

                    if total is not None and received > total:
                        raise DownloadValidationError(
                            f"Response exceeds Content-Length: "
                            f"{received} > {total}"
                        )

                    # Do not create an output file until a NetCDF signature
                    # has been received. Never append to an old output file.
                    with task.path.open("wb") as out:
                        touched = True

                        # An invalid header distinguishes an unfinished
                        # direct-to-.nc transfer without any sidecar file.
                        out.write(b"\x00" * 8)
                        out.write(first[8:])
                        byte_bar.update(received)

                        for block in chunks:
                            if not block:
                                continue
                            received += len(block)
                            if total is not None and received > total:
                                raise DownloadValidationError(
                                    f"Response exceeds Content-Length: "
                                    f"{received} > {total}"
                                )
                            out.write(block)
                            byte_bar.update(len(block))

                        if received < 128 or (
                            total is not None and received != total
                        ):
                            raise requests.RequestException(
                                f"Incomplete transfer: received={received}, "
                                f"expected={total}"
                            )

                        # Persist the payload before publishing its signature.
                        out.flush()
                        if os.fstat(out.fileno()).st_size != received:
                            raise OSError(
                                f"Local file size differs from received bytes: "
                                f"{received}"
                            )
                        os.fsync(out.fileno())

                        # Now make the completed response recognizable as NC.
                        out.seek(0)
                        out.write(signature)
                        out.flush()
                        os.fsync(out.fileno())

            # Validate the downloaded NetCDF, including pressure level,
            # PF member dimension and the requested hindcast year.
            if not already_done(task):
                raise DownloadValidationError(
                    "Downloaded data failed NetCDF variable/level/M/hdate "
                    "validation"
                )

            completed = True
            return "ok", str(task.path)

        except (requests.RequestException, OSError) as exc:
            retry_error = exc
        except (DownloadValidationError, ValueError, RuntimeError) as exc:
            return "failed", f"{task.path.name}: {exc}"

        finally:
            if touched and not completed:
                try:
                    task.path.unlink(missing_ok=True)
                except OSError as exc:
                    say(f"[CLEANUP WARNING] {task.path}: {exc}")

        if attempt == RETRIES:
            return "failed", (
                f"{task.path.name}: "
                f"{type(retry_error).__name__}: {retry_error}"
            )

        delay = min(MAX_BACKOFF, 4 * 2 ** (attempt - 1))
        delay += random.uniform(0, 5)
        say(
            f"[RETRY {attempt}/{RETRIES}] {task.path.name}: "
            f"{type(retry_error).__name__}: {str(retry_error)[:90]}; "
            f"restart from byte zero in {delay:.0f}s"
        )
        time.sleep(delay)

    return "failed", f"{task.path.name}: retries exhausted"


def cli():
    p = argparse.ArgumentParser(
        description="Download ALL missing CY48 CF/PF variables and pressure levels")
    p.add_argument("--start", default=START.isoformat())
    p.add_argument("--end", default=END.isoformat())
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--probe-workers", type=int, default=PROBE_WORKERS)
    p.add_argument("--probe-budget", type=int, default=360)
    p.add_argument("--probe-limit", type=int, default=80)
    p.add_argument("--variables", nargs="+", choices=tuple(VAR_PATHS),
                   type=str.upper, default=list(VAR_PATHS))
    p.add_argument("--members", nargs="+", choices=MEMBERS,
                   type=str.upper, default=list(MEMBERS))
    p.add_argument("--levels", nargs="+", type=int, default=list(LEVELS))
    p.add_argument("--hindcast-start", type=int, default=HINDCAST_START)
    p.add_argument("--hindcast-end", type=int, default=HINDCAST_END)
    p.add_argument("--retry-rounds", type=int, default=2,
                   help="Download/retry passes on only outstanding tasks; default=2")
    p.add_argument("--round-delay", type=int, default=60,
                   help="Seconds between failed-task retry passes")
    p.add_argument("--force-probe", action="store_true",
                   help="Reverify cached URL templates (slower)")
    p.add_argument("--max-dates", type=int, default=0)
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--show-urls", action="store_true")
    p.add_argument("--verbose-probes", action="store_true")
    p.add_argument("--batch-dates", type=int, default=2,
                   help="Old option, accepted but ignored")
    return p.parse_args()



# ---------------------------------------------------------------------------
# Restart policy:
#   1. Saved failures exist -> only inspect/retry those recorded tasks.
#      No whole-directory scan before the retry.
#   2. No saved failures -> make a complete NetCDF inventory first.
#   3. After any downloading, always make a complete NetCDF inventory.
#   4. Save the outstanding inventory as both JSON (machine-readable) and
#      TXT (human-readable).  The next invocation starts from the JSON/TXT.
# ---------------------------------------------------------------------------

FAILURES_JSON = "failed_downloads_CY48.json"
FAILURES_TXT = "failed_downloads_CY48.txt"
FILE_RE = re.compile(
    r"ECMWF_S2S_RFC_CY48_(?P<day>\d{8})_"
    r"(?P<var>PRE|TMAX|T2M|U|V|W|Q|GHT)"
    r"(?:_(?P<level>\d+)hPa)?_(?P<member>CF|PF)"
    r"(?:_hdate(?P<hdate>\d{4}))?\.nc"
)


def validate_run(args):
    if not (1 <= args.workers <= 10000 and 1 <= args.probe_workers <= 20):
        sys.exit("workers must be 1..10000 and probe-workers 1..20")
    if args.probe_budget <= 0 or args.probe_limit <= 0:
        sys.exit("Invalid probe limits")
    if not args.levels or any(x <= 0 for x in args.levels):
        sys.exit("Invalid pressure levels")
    if not (1900 <= args.hindcast_start <= args.hindcast_end <= 2022):
        sys.exit("Invalid CY48 historical years (must be <= 2022)")
    if not 1 <= args.retry_rounds <= 10:
        sys.exit("--retry-rounds must be 1..10")
    if args.round_delay < 0:
        sys.exit("--round-delay must be >= 0")

    try:
        start = date.fromisoformat(args.start)
        end = date.fromisoformat(args.end)
    except ValueError as exc:
        sys.exit(f"Invalid date: {exc}")
    if start.year != 2023 or end.year != 2023 or start > end:
        sys.exit("This CY48 script accepts the year 2023 only")

    disk = Path("/Volumes/My Passport")
    if (sys.platform == "darwin"
            and (args.output == disk or disk in args.output.parents)
            and not disk.is_mount()):
        sys.exit(f"External drive not mounted: {disk}")

    day_list = list(dates(start, end))
    if args.max_dates > 0:
        day_list = day_list[:args.max_dates]
    if not day_list:
        sys.exit("No Monday/Thursday dates")
    args.output.mkdir(parents=True, exist_ok=True)
    return day_list


def task_total(args, day_list):
    yearly_count = args.hindcast_end - args.hindcast_start + 1
    per_day = 0
    for var in dict.fromkeys(args.variables):
        for member in dict.fromkeys(args.members):
            levels = len(set(args.levels)) if var in PRESSURE_VARS else 1
            years = yearly_count if is_yearly(var, member) else 1
            per_day += levels * years
    return len(day_list) * per_day


def expected_tasks(args, day_list):
    """Generate expected tasks. Only called during a FULL inventory pass."""
    for day in day_list:
        for var in dict.fromkeys(args.variables):
            for member in dict.fromkeys(args.members):
                yearly = is_yearly(var, member)
                old_levels = frozenset()
                if var in PRESSURE_VARS and not yearly:
                    # Legacy CF combined-pressure files are still accepted.
                    old_path = filename(args.output, day, var, member)
                    legacy_levels = nc_info(old_path, var, member)
                    if legacy_levels is not None:
                        old_levels = frozenset(legacy_levels)
                years = (
                    range(args.hindcast_start, args.hindcast_end + 1)
                    if yearly else (None,)
                )
                levels = (
                    tuple(dict.fromkeys(args.levels))
                    if var in PRESSURE_VARS else (None,)
                )
                for historical_year in years:
                    for level in levels:
                        task = Task(
                            day, var, member, level,
                            filename(args.output, day, var, member, level,
                                     historical_year),
                            historical_year
                        )
                        yield task, old_levels


def inventory(args, day_list, heading):
    """
    FULL file-system audit with NetCDF-content validation.
    Return (outstanding tasks, detail by absolute task path, existing count).
    This function must NOT be called before downloading in recovery mode.
    """
    missing = []
    details = {}
    existing = 0
    expected = task_total(args, day_list)

    with tqdm(total=expected, desc=heading, unit="file") as bar:
        for task, old_levels in expected_tasks(args, day_list):
            if already_done(task, old_levels):
                existing += 1
            else:
                missing.append(task)
                if task.path.exists():
                    issue = "INVALID: existing .nc failed NetCDF verification"
                else:
                    issue = "MISSING: no valid .nc file"
                details[str(task.path)] = issue
            bar.update()
            if bar.n % 200 == 0:
                bar.set_postfix(existing=existing, outstanding=len(missing))

    say(f"[{heading}] expected={expected}, valid={existing}, "
        f"missing_or_invalid={len(missing)}")
    return missing, details, existing


def parse_record_task(text, args, allowed_days):
    """
    Decode JSON records and legacy TXT failure lines into canonical tasks.
    Never trust a saved absolute path: reconstruct the path from task metadata.
    Out-of-scope records are ignored, and discovered at final audit if needed.
    """
    match = FILE_RE.search(str(text))
    if not match:
        return None
    try:
        day_text = match.group("day")
        day = date(int(day_text[:4]), int(day_text[4:6]), int(day_text[6:8]))
        var = match.group("var")
        member = match.group("member")
        level = int(match.group("level")) if match.group("level") else None
        hdate = int(match.group("hdate")) if match.group("hdate") else None
    except (TypeError, ValueError):
        return None

    if day not in allowed_days:
        return None
    if var not in args.variables or member not in args.members:
        return None
    if var in PRESSURE_VARS:
        if level not in args.levels:
            return None
    elif level is not None:
        return None

    if is_yearly(var, member):
        if hdate is None or not (args.hindcast_start <= hdate <= args.hindcast_end):
            return None
    elif hdate is not None:
        return None

    return Task(day, var, member, level,
                filename(args.output, day, var, member, level, hdate), hdate)


def read_previous_failures(args, day_list):
    """
    Prefer the new JSON manifest, with backward compatibility for the original
    failed_downloads_CY48.txt (FAILED <name> / UNAVAILABLE <path>).
    Reading these two tiny records does not traverse the existing .nc files.
    """
    json_path = args.output / FAILURES_JSON
    txt_path = args.output / FAILURES_TXT
    allowed_days = set(day_list)

    candidates = []
    source = None
    if json_path.is_file():
        doc = read_json(json_path)
        records = doc.get("records")
        if isinstance(records, list) and records:
            candidates = [
                record.get("path", "") if isinstance(record, dict) else str(record)
                for record in records
            ]
            source = str(json_path)
        elif records == []:
            # An explicitly empty JSON manifest means no known failures.
            return [], str(json_path), 0
        else:
            say("[WARN] Failure JSON is unreadable; checking legacy TXT.")

    if not candidates and txt_path.is_file():
        lines = txt_path.read_text(encoding="utf-8").splitlines()
        candidates = [line for line in lines if FILE_RE.search(line)]
        if candidates:
            source = str(txt_path)

    unique = {}
    for item in candidates:
        task = parse_record_task(item, args, allowed_days)
        if task is not None:
            unique[str(task.path)] = task

    if candidates and not unique:
        say("[WARN] Previous failure records do not match the current "
            "date/variable/member/level/year selection; using FULL scan.")
    return list(unique.values()), source, len(candidates)


def failure_record(args, task, issue, download_note=None):
    """Represent each outstanding task in a stable, parseable manifest."""
    try:
        relative = task.path.relative_to(args.output).as_posix()
    except ValueError:
        relative = str(task.path)
    reason = issue
    if download_note:
        reason += "; last_download_error=" + str(download_note).replace("\n", " ")[:500]
    status = ("FAILED" if download_note else
              "INVALID" if task.path.exists() else "MISSING")
    return {"path": relative, "status": status, "reason": reason}


def save_failures(args, problems, details, download_errors):
    """Save the final FULL inventory, atomically. Empty means verified complete."""
    json_path = args.output / FAILURES_JSON
    txt_path = args.output / FAILURES_TXT
    if not problems:
        json_path.unlink(missing_ok=True)
        txt_path.unlink(missing_ok=True)
        say("[LOG] Full audit passed; previous failure records cleared.")
        return

    records = [
        failure_record(args, task, details[str(task.path)],
                       download_errors.get(str(task.path)))
        for task in problems
    ]
    scope = {
        "start": args.start, "end": args.end, "max_dates": args.max_dates,
        "variables": list(dict.fromkeys(args.variables)),
        "members": list(dict.fromkeys(args.members)),
        "levels": list(dict.fromkeys(args.levels)),
        "hindcast_start": args.hindcast_start,
        "hindcast_end": args.hindcast_end
    }
    write_json(json_path, {"version": 1, "scope": scope, "records": records})

    lines = [
        f'{record["status"]} {record["path"]}: {record["reason"]}'
        for record in records
    ]
    temp = txt_path.with_name(txt_path.name + ".tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(txt_path)
    say(f"[FAIL MANIFEST] {len(records)} tasks -> {json_path}")
    say(f"[FAIL REPORT] {txt_path}")


def download_batch(args, tasks, pass_label):
    """
    Probe URL templates, then download ONLY the supplied task list.
    Return (failed_by_path, counters).  No full filesystem inventory here.
    """
    waiting = defaultdict(deque)
    for task in tasks:
        waiting[(task.var, task.member)].append(task)

    cache_file = args.output / "validated_templates_CY48_levels.json"
    cache = read_json(cache_file)
    validated = {}
    failures = {}
    stats = dict(ok=0, skipped=0, failed=0, unavailable=0, probe_ok=0)

    with (
        tqdm(total=len(tasks), desc=pass_label, unit="file") as files_bar,
        tqdm(desc="Transferred", unit="B", unit_scale=True,
             disable=args.probe_only) as bytes_bar,
        futures.ThreadPoolExecutor(max_workers=args.probe_workers) as probe_pool,
        futures.ThreadPoolExecutor(max_workers=args.workers) as down_pool
    ):
        probe_jobs = {}
        ready = deque()
        for group, group_tasks in waiting.items():
            day_samples = list(dict.fromkeys(t.day for t in group_tasks))
            key = cache_group_key(group)
            cached = verified_cached_template(group, cache.get(key))
            if cached is not None and not args.force_probe and not args.probe_only:
                validated[group] = cached
                ready.append(group)
                say(f"[CACHE] {group[0]}/{group[1]}: "
                    f"{len(group_tasks)} targets, reuse validated URL")
            else:
                job = probe_pool.submit(
                    discover, group, day_samples, cache.get(key), args)
                probe_jobs[job] = group

        in_flight = {}
        while probe_jobs or ready or in_flight:
            if not args.probe_only:
                while ready and len(in_flight) < args.workers:
                    group = ready.popleft()
                    task = waiting[group].popleft()
                    job = down_pool.submit(
                        fetch, task, validated[group], bytes_bar, args.show_urls)
                    in_flight[job] = task
                    if waiting[group]:
                        ready.append(group)

            all_jobs = tuple(probe_jobs) + tuple(in_flight)
            if not all_jobs:
                break
            done, _ = futures.wait(
                all_jobs, return_when=futures.FIRST_COMPLETED)
            for job in done:
                if job in probe_jobs:
                    group = probe_jobs.pop(job)
                    try:
                        _, template, error = job.result()
                    except Exception as exc:
                        template, error = None, f"{type(exc).__name__}: {exc}"
                    if template is None:
                        for task in waiting[group]:
                            failures[str(task.path)] = (
                                f"URL probe failed for {task.var}/{task.member}: "
                                f"{error}"
                            )
                            stats["unavailable"] += 1
                            files_bar.update()
                        say(f"[UNAVAILABLE] {group[0]}/{group[1]}: {error}")
                        waiting[group].clear()
                    else:
                        validated[group] = template
                        key = cache_group_key(group)
                        cache[key] = dict(base=template.base, op=template.op,
                                          date_style=template.date_style)
                        write_json(cache_file, cache)
                        say(f"[VALID] {group[0]}/{group[1]}: "
                            f"{len(waiting[group])} targets")
                        if args.probe_only:
                            n = len(waiting[group])
                            stats["probe_ok"] += n
                            files_bar.update(n)
                            waiting[group].clear()
                        else:
                            ready.append(group)
                else:
                    task = in_flight.pop(job)
                    try:
                        status, note = job.result()
                    except Exception as exc:
                        status, note = "failed", (
                            f"{type(exc).__name__}: {exc}")
                    stats[status] += 1
                    if status == "failed":
                        failures[str(task.path)] = note
                        say("[FAILED] " + note)
                    files_bar.update()
            files_bar.set_postfix(
                ok=stats["ok"], failed=stats["failed"],
                unavailable=stats["unavailable"], skipped=stats["skipped"])

    say(f"[{pass_label}] " + " ".join(f"{k}={v}" for k, v in stats.items()))
    return failures, stats


def main():
    args = cli()
    day_list = validate_run(args)
    say(f"[TIMEOUT] connect={CONNECT_TIMEOUT}s read={READ_TIMEOUT}s "
        f"probe_read={PROBE_READ_TIMEOUT}s retries={RETRIES}")
    say("[SCOPE] CF except TMAX: all hdates; CF TMAX and all PF: yearly files")
    say(f"[HDATE] {args.hindcast_start}..{args.hindcast_end}; "
        f"PF members >= {MIN_PF_MEMBERS}; pressure_levels={args.levels}")

    say("[DOWNLOAD MODE] Direct .nc; no persistent partial files; "
        "failed transfers restart from byte zero.")

    # Probe mode does not change recovery logs or download data files.
    if args.probe_only:
        tasks, _, _ = inventory(args, day_list, "PROBE SCAN")
        if not tasks:
            say("[PROBE] No outstanding files to probe.")
            return
        if not ACCESS_KEY:
            sys.exit("Set IRI_ACCESS_KEY in your environment before probing.")
        download_batch(args, tasks, "URL PROBE")
        say("[PROBE FINISHED] No new data files downloaded; "
            "failure reports unchanged.")
        return

    saved, source, saved_count = read_previous_failures(args, day_list)
    if saved:
        # Critical: no call to inventory() before these targeted downloads.
        say(f"[RECOVERY MODE] {saved_count} recorded failures in {source}; "
            f"retry ONLY {len(saved)} in-scope tasks.")
        say("[RECOVERY MODE] Skipping complete pre-download disk traversal.")
        candidates = saved
        pre_scanned = False
    else:
        say("[FULL SCAN MODE] No usable previous failures; "
            "checking every expected NetCDF before downloading.")
        candidates, _, _ = inventory(args, day_list, "INITIAL SCAN")
        pre_scanned = True

    # Examine just the candidate files.  Previously fixed files need no URL
    # probe and no network request.  Does NOT scan unrelated existing files.
    pending = []
    already_fixed = 0
    for task in candidates:
        if already_done(task):
            already_fixed += 1
        else:
            pending.append(task)
    if already_fixed:
        say(f"[TARGET CHECK] {already_fixed} recorded targets already valid; "
            "skipped without download.")

    if pending and not ACCESS_KEY:
        sys.exit("Set IRI_ACCESS_KEY in your environment before downloading.")

    download_errors = {}
    for n in range(1, args.retry_rounds + 1):
        if not pending:
            break
        say(f"========== CY48 TARGETED PASS {n}/{args.retry_rounds}: "
            f"{len(pending)} files ==========")
        failures, _ = download_batch(
            args, pending, f"PASS {n}/{args.retry_rounds}")

        # Success and skipped tasks are removed. Only failed/unavailable
        # tasks are requested again in the next retry pass.
        pending = [
            task for task in pending
            if str(task.path) in failures
        ]
        download_errors = failures
        if pending and n < args.retry_rounds:
            say(f"[RETRY REMAINING] {len(pending)} files; "
                f"sleep {args.round_delay}s before retry.")
            if args.round_delay:
                time.sleep(args.round_delay)

    if not candidates and pre_scanned:
        # A complete initial audit found nothing to download. No need to
        # perform the same complete audit a second time.
        say("[COMPLETE] All files validated in the initial full scan.")
        save_failures(args, [], {}, {})
        return

    # Required: always perform a COMPLETE file-by-file audit after downloading
    # or after retrying an earlier failure manifest. Rebuild the manifest from
    # the actual on-disk result, not merely from HTTP success/failure counters.
    say("[FINAL AUDIT] Checking ALL expected files and NetCDF contents.")
    problems, details, existing = inventory(
        args, day_list, "FINAL AUDIT")
    save_failures(args, problems, details, download_errors)

    if problems:
        say(f"[INCOMPLETE] Valid={existing}, outstanding={len(problems)}. "
            f"See {args.output / FAILURES_TXT}")
        # Show filenames in the console too, including failures that were
        # never attempted in recovery mode (found by the final audit).
        for task in problems:
            note = download_errors.get(str(task.path))
            issue = details[str(task.path)]
            say(f"[OUTSTANDING] {task.path}: {issue}"
                + (f"; download_error={note}" if note else ""))
        sys.exit(1)
    say("[COMPLETE] Final full audit passed: all requested files exist "
        "and validate successfully.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; valid .nc files are preserved. "
              "An unfinished direct transfer is removed when possible, "
              "or rejected by the next inventory. "
              "Any prior failure manifest is preserved.")
        sys.exit(130)
