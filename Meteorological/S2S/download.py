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
The original download workers, restart and validation are retained.
Restart-safe: existing .nc.part files are verified and resumed.
If the server ignores HTTP Range, the downloaded prefix is verified
before any new bytes are appended; no existing partial is overwritten.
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

ACCESS_KEY = os.environ.get("IRI_ACCESS_KEY", "37c17c8b223815b8687224f74dec34e75df4cb4e8033b918c38a0c52dd9f35789fd0a849687d7a89ca26cc95e908c685a46d0ff4").strip()
OUTPUT = Path("/Volumes/My Passport/s2s")
START, END = date(2023, 4, 1), date(2023, 8, 31)
WORKERS, PROBE_WORKERS = 100, 10
LEVELS = (200, 500, 700, 850, 925)
MEMBERS = ("CF", "PF")
HINDCAST_START, HINDCAST_END = 2003, 2022
MIN_PF_MEMBERS = 10
VAR_PATHS = {
    "PRE": (".sfc_precip/.tp", "tp"),
    "TMAX": (".surface_6hrly/.mx2t6", "mx2t6"),
    "T2M": (".2m_above_ground/.2t", "2t"),
    "U": (".pressure_level_u/.u", "u"),
    "V": (".pressure_level_v/.v", "v"),
    "W": (".pressure_level_w/.w", "w"),
    "Q": (".pressure_level_q/.q", "q"),
    "GHT": (".pressure_level_gh/.gh", "gh"),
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
RESUME_OVERLAP = 64 * 1024  # Compare the last 64 KiB when using HTTP Range.

LOCK = Lock()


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
    s.headers.update({"User-Agent": "ECMWF-CY48-20files/5.0",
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
        with Dataset(str(path), "r") as ds:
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


class ResumeIntegrityError(ValueError):
    """A local partial or remote response cannot be safely continued."""


def part_has_nc_signature(path):
    """Accept even a tiny interrupted NetCDF header; never delete old data."""
    try:
        with path.open("rb") as stream:
            head = stream.read(8)
        return bool(head) and any(
            magic.startswith(head) if len(head) < len(magic)
            else head.startswith(magic)
            for magic in MAGIC
        )
    except OSError:
        return False


def expected_size(resp, requested_start):
    """Validate 206 byte ranges; return the full remote object size if known."""
    if resp.status_code == 206:
        m = re.fullmatch(
            r"bytes\s+(\d+)-(\d+)/(\d+|\*)",
            resp.headers.get("Content-Range", "").strip(),
            flags=re.IGNORECASE,
        )
        if not m:
            raise ResumeIntegrityError("206 response lacks valid Content-Range")
        start, end = int(m.group(1)), int(m.group(2))
        total = None if m.group(3) == "*" else int(m.group(3))
        if start != requested_start or end < start or (
            total is not None and end >= total
        ):
            raise ResumeIntegrityError(
                f"Invalid Content-Range: {resp.headers.get('Content-Range')!r}; "
                f"requested start={requested_start}"
            )
        return total

    length = resp.headers.get("Content-Length", "")
    return int(length) if length.isdigit() else None


def stream_into_part(response, part, offset, range_start, byte_bar, on_verified):
    """
    A partial file is opened in append-only mode. Before appending:
      - for 206, compare the overlap bytes returned by the server;
      - for 200, compare the ENTIRE previously downloaded prefix.

    If a comparison fails or the stream ends early, preserve the old partial.
    """
    chunks = response.iter_content(chunk_size=1024 * 1024)

    if offset:
        left_to_check = offset - range_start
        received = False
        ready_to_append = False

        with part.open("rb") as old, part.open("ab") as out:
            old.seek(range_start)
            for block in chunks:
                if not block:
                    continue
                received = True
                if left_to_check:
                    n = min(len(block), left_to_check)
                    if old.read(n) != block[:n]:
                        raise ResumeIntegrityError(
                            "Remote bytes differ from .part; original .part "
                            "is preserved (no overwrite)."
                        )
                    left_to_check -= n
                    block = block[n:]

                if not left_to_check and not ready_to_append:
                    on_verified()
                    ready_to_append = True

                if block:
                    out.write(block)
                    byte_bar.update(len(block))

            if not received or left_to_check:
                raise requests.RequestException(
                    "Response ended before the saved .part prefix was verified"
                )
            out.flush()
            os.fsync(out.fileno())
        return

    # New file: validate first bytes before creating/truncating a .part file.
    first = bytearray()
    for block in chunks:
        if block:
            first.extend(block)
        if len(first) >= 8:
            break
    if len(first) < 8 or not any(first.startswith(magic) for magic in MAGIC):
        raise ResumeIntegrityError("Server returned non-NetCDF or empty response")

    on_verified()
    with part.open("wb") as out:
        out.write(first)
        byte_bar.update(len(first))
        for block in chunks:
            if block:
                out.write(block)
                byte_bar.update(len(block))
        out.flush()
        os.fsync(out.fileno())


def fetch(task, template, byte_bar, show_urls=False):
    if already_done(task):
        return "skipped", str(task.path)

    task.path.parent.mkdir(parents=True, exist_ok=True)
    url = endpoint(template, task)
    if show_urls:
        say("[URL] " + url)

    part = task.path.with_name(task.path.name + ".part")
    metadata = task.path.with_name(task.path.name + ".part.json")

    for attempt in range(1, RETRIES + 1):
        try:
            meta = read_json(metadata)
            offset = part.stat().st_size if part.exists() else 0

            if offset and not part_has_nc_signature(part):
                raise ResumeIntegrityError(
                    f"Existing {part.name} has an invalid NetCDF header; "
                    "please inspect it manually. No files were deleted."
                )

            # A completed download may have been interrupted before .part -> .nc.
            if offset and meta.get("total") == offset:
                partial_task = Task(
                    task.day, task.var, task.member, task.level, part,
                    task.hindcast_year
                )
                if already_done(partial_task):
                    part.replace(task.path)
                    metadata.unlink(missing_ok=True)
                    say(f"[RECOVERED] Completed .part: {task.path.name}")
                    return "ok", str(task.path)

            changed_url = bool(
                offset and meta.get("url") and meta["url"] != url
            )
            headers = {}
            range_start = 0
            if offset:
                if changed_url:
                    # A new URL may generate different data. Force full-prefix
                    # comparison rather than trusting only the last 64 KiB.
                    say(f"[VERIFY] URL changed: check full .part prefix "
                        f"({offset:,} bytes) for {task.path.name}")
                else:
                    range_start = max(0, offset - RESUME_OVERLAP)
                    headers["Range"] = f"bytes={range_start}-"
                    validator = meta.get("etag") or meta.get("last_modified")
                    if validator and not str(validator).startswith("W/"):
                        headers["If-Range"] = validator

            with sess_new() as s:
                with s.get(
                    url, stream=True, headers=headers,
                    timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)
                ) as response:
                    check_auth(response)
                    if response.status_code in (429, 500, 502, 503, 504):
                        raise requests.RequestException(
                            f"HTTP {response.status_code}"
                        )
                    if response.status_code == 416:
                        # Some servers answer 416 when .part is already complete.
                        full = re.fullmatch(
                            r"bytes\s+\*/(\d+)",
                            response.headers.get("Content-Range", "").strip(),
                            flags=re.IGNORECASE,
                        )
                        server_size = int(full.group(1)) if full else None
                        if offset and (meta.get("total") == offset or
                                       server_size == offset):
                            partial_task = Task(
                                task.day, task.var, task.member, task.level,
                                part, task.hindcast_year
                            )
                            if already_done(partial_task):
                                part.replace(task.path)
                                metadata.unlink(missing_ok=True)
                                return "ok", str(task.path)
                        raise ResumeIntegrityError(
                            "HTTP 416: saved .part cannot be safely resumed; "
                            "partial data preserved"
                        )
                    if response.status_code not in (200, 206):
                        raise ValueError(f"HTTP {response.status_code}")

                    encoding = response.headers.get(
                        "Content-Encoding", "identity"
                    ).lower()
                    if encoding not in ("", "identity"):
                        raise ResumeIntegrityError(
                            f"Content-Encoding={encoding!r}: byte-level resume "
                            "would be unsafe; partial preserved"
                        )

                    if response.status_code == 206:
                        actual_start = range_start if offset and not changed_url else 0
                        total = expected_size(response, actual_start)
                        verify_start = actual_start
                    else:
                        # Range ignored / If-Range changed / new URL: compare
                        # every existing byte before appending. This still uses
                        # network bandwidth for the prefix, unavoidably.
                        total = expected_size(response, 0)
                        verify_start = 0
                        if offset:
                            say(f"[RANGE-IGNORED] Server sent HTTP 200; "
                                f"verifying {offset:,} existing bytes before "
                                f"append: {task.path.name}")

                    if total is not None and total < offset:
                        raise ResumeIntegrityError(
                            f"Remote length {total} is shorter than saved "
                            f".part length {offset}; partial preserved"
                        )

                    if offset and response.status_code == 206:
                        if (meta.get("total") is not None
                                and total is not None
                                and meta["total"] != total):
                            raise ResumeIntegrityError(
                                "Remote total size changed; partial preserved"
                            )
                        for key, header in (
                            ("etag", "ETag"),
                            ("last_modified", "Last-Modified"),
                        ):
                            if (meta.get(key)
                                    and response.headers.get(header)
                                    and meta[key] != response.headers[header]):
                                raise ResumeIntegrityError(
                                    f"Remote {header} changed; partial preserved"
                                )
                        say(f"[RESUME] {task.path.name}: existing={offset:,} B, "
                            f"checking overlap={offset - verify_start:,} B")

                    newmeta = {
                        "url": url,
                        "total": total,
                        "etag": response.headers.get("ETag") or meta.get("etag"),
                        "last_modified": response.headers.get("Last-Modified")
                                         or meta.get("last_modified"),
                    }

                    stream_into_part(
                        response, part, offset, verify_start, byte_bar,
                        on_verified=lambda: write_json(metadata, newmeta),
                    )

            actual = part.stat().st_size
            if actual < 128 or (total is not None and actual != total):
                raise requests.RequestException(
                    f"Incomplete: saved={actual} expected={total}"
                )

            level_info = nc_info(part, task.var, task.member, task.hindcast_year)
            if level_info is None or (
                task.level is not None and level_info != {task.level}
            ):
                raise ResumeIntegrityError(
                    "Downloaded data failed NetCDF variable/level/M/hdate "
                    "validation; .part retained for inspection"
                )

            part.replace(task.path)
            metadata.unlink(missing_ok=True)
            return "ok", str(task.path)

        except (ResumeIntegrityError, ValueError, RuntimeError) as exc:
            return "failed", f"{task.path.name}: {exc}"
        except (requests.RequestException, OSError) as exc:
            if attempt == RETRIES:
                return "failed", (
                    f"{task.path.name}: {type(exc).__name__}: {exc}; "
                    ".part preserved for a future restart"
                )
            delay = min(MAX_BACKOFF, 4 * 2 ** (attempt - 1)) + random.uniform(0, 5)
            say(f"[RETRY {attempt}/{RETRIES}] {task.path.name}: "
                f"{type(exc).__name__}: {str(exc)[:90]}; sleep={delay:.0f}s")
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
                   help="Full inventory + download passes; default=2")
    p.add_argument("--round-delay", type=int, default=60,
                   help="Seconds between passes if some files are missing")
    p.add_argument("--force-probe", action="store_true",
                   help="Reverify cached URL templates (slower)")
    p.add_argument("--max-dates", type=int, default=0)
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--show-urls", action="store_true")
    p.add_argument("--verbose-probes", action="store_true")
    p.add_argument("--batch-dates", type=int, default=2,
                   help="Old option, accepted but ignored")
    return p.parse_args()


def run_round(args):
    if not ACCESS_KEY:
        sys.exit("Set IRI_ACCESS_KEY before running.")
    if not (1 <= args.workers <= 200 and 1 <= args.probe_workers <= 20):
        sys.exit("workers must be 1..200 and probe-workers 1..20")
    if args.probe_budget <= 0 or args.probe_limit <= 0:
        sys.exit("Invalid probe limits")
    if not args.levels or any(x <= 0 for x in args.levels):
        sys.exit("Invalid pressure levels")
    if not (1900 <= args.hindcast_start <= args.hindcast_end <= 2022):
        sys.exit("Invalid CY48 historical years (must be <= 2022)")

    try:
        start = date.fromisoformat(args.start)
        end = date.fromisoformat(args.end)
    except ValueError as exc:
        sys.exit(f"Invalid date: {exc}")
    if start.year != 2023 or end.year != 2023 or start > end:
        sys.exit("This CY48 script accepts the year 2023 only")
    start = max(start, date(2023, 4, 1))

    disk = Path("/Volumes/My Passport")
    if (sys.platform == "darwin"
            and (args.output == disk or disk in args.output.parents)
            and not disk.is_mount()):
        sys.exit(f"External drive not mounted: {disk}")

    days = list(dates(start, end))
    if args.max_dates > 0:
        days = days[:args.max_dates]
    if not days:
        sys.exit("No Monday/Thursday dates")

    args.output.mkdir(parents=True, exist_ok=True)
    waiting = defaultdict(deque)
    stats = dict(existing=0, ok=0, skipped=0, failed=0,
                 unavailable=0, probe_ok=0)
    total = 0

    # Scan S date x variable x member x P level x historical year.
    for day in days:
        for var in dict.fromkeys(args.variables):
            for member in dict.fromkeys(args.members):
                yearly = is_yearly(var, member)
                historical_years = (
                    range(args.hindcast_start, args.hindcast_end + 1)
                    if yearly else (None,)
                )
                levels = (dict.fromkeys(args.levels)
                          if var in PRESSURE_VARS else (None,))
                old_levels = frozenset()
                # For year-split tasks, legacy all-hdate files never count.
                if var in PRESSURE_VARS and not yearly:
                    old_path = filename(args.output, day, var, member)
                    old_info = nc_info(old_path, var, member)
                    if old_info is not None:
                        old_levels = old_info
                for hindcast_year in historical_years:
                    for level in levels:
                        total += 1
                        task = Task(
                            day, var, member, level,
                            filename(args.output, day, var, member,
                                     level, hindcast_year),
                            hindcast_year
                        )
                        if already_done(task, old_levels):
                            stats["existing"] += 1
                        else:
                            waiting[(var, member)].append(task)

    say(f"[TIMEOUT] connect={CONNECT_TIMEOUT}s read={READ_TIMEOUT}s "
        f"probe_read={PROBE_READ_TIMEOUT}s retries={RETRIES}")
    say(f"[SCAN] expected={total} existing={stats['existing']} "
        f"missing={total-stats['existing']}, "
        f"date_count={len(days)}, download_threads={args.workers}")
    say("[SCOPE] CF other than TMAX = original all-hdate files; "
        "CF TMAX and ALL PF = per-hdate-year files")
    say(f"[HDATE] years={args.hindcast_start}..{args.hindcast_end}; "
        f"PF members >= {MIN_PF_MEMBERS}; "
        "pressure_levels=" + ",".join(map(str, args.levels)))

    cache_file = args.output / "validated_templates_CY48_levels.json"
    cache = read_json(cache_file)
    failures = []
    validated = {}
    with (
        tqdm(total=total, initial=stats["existing"],
             desc="Files", unit="file") as files_bar,
        tqdm(desc="Transferred", unit="B", unit_scale=True,
             disable=args.probe_only) as bytes_bar,
        futures.ThreadPoolExecutor(max_workers=args.probe_workers) as probe_pool,
        futures.ThreadPoolExecutor(max_workers=args.workers) as down_pool,
    ):
        probe_jobs = {}
        ready = deque()
        for group, group_tasks in waiting.items():
            day_list = list(dict.fromkeys(t.day for t in group_tasks))
            key = cache_group_key(group)
            cached = verified_cached_template(group, cache.get(key))
            if cached is not None and not args.force_probe and not args.probe_only:
                validated[group] = cached
                ready.append(group)
                say(f"[CACHE] {group[0]}/{group[1]}: "
                    f"{len(group_tasks)} files, reuse validated URL")
            else:
                job = probe_pool.submit(
                    discover, group, day_list, cache.get(key), args)
                probe_jobs[job] = group

        in_flight = {}
        while probe_jobs or ready or in_flight:
            # Whenever a download ends, submit the next distinct file.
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
                            failures.append(f"UNAVAILABLE {task.path}: {error}")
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
                        say(f"[VALID] {group[0]}/{group[1]} "
                            f"{len(waiting[group])} files remaining")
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
                        status, note = "failed", f"{task.path}: {exc}"
                    stats[status] += 1
                    if status == "failed":
                        failures.append("FAILED " + note)
                        say("[FAILED] " + note)
                    files_bar.update()
            files_bar.set_postfix(
                ok=stats["ok"], existing=stats["existing"],
                failed=stats["failed"], unavailable=stats["unavailable"])

    error_log = args.output / "failed_downloads_CY48.txt"
    if failures:
        error_log.write_text("\n".join(failures) + "\n", encoding="utf-8")
        say("[FAIL LOG] " + str(error_log))
    else:
        error_log.unlink(missing_ok=True)
    say("[FINISHED] " + " ".join(f"{k}={v}" for k, v in stats.items()))
    say("[OUTPUT] " + str(args.output / "CY48"))
    return stats


def main():
    args = cli()
    if not 1 <= args.retry_rounds <= 10:
        sys.exit("--retry-rounds must be 1..10")
    if args.round_delay < 0:
        sys.exit("--round-delay must be >= 0")

    rounds = 1 if args.probe_only else args.retry_rounds
    for n in range(1, rounds + 1):
        say(f"========== CY48 PASS {n}/{rounds} ==========")
        stats = run_round(args)
        if args.probe_only:
            say("[PROBE FINISHED] Only checked URLs; no new files downloaded.")
            return
        outstanding = stats["failed"] + stats["unavailable"]
        if outstanding == 0:
            say("[COMPLETE] All requested tasks have been downloaded or exist.")
            return
        if n < rounds:
            say(f"[INCOMPLETE] {outstanding} files still missing; "
                f"recheck disk, retry failed groups in {args.round_delay}s")
            time.sleep(args.round_delay)
    sys.exit("Some files remain missing; see failed_downloads_CY48.txt. "
             "Existing valid files and .part data are preserved.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; completed .nc and partial .nc.part files are preserved.")
        sys.exit(130)
