#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IRIDL 直连下载（不经 Motrix）

特点：
- 每个文件单连接（IRIDL 单连接即可到 250-500 KB/s，分段反而多余）
- 适当多个文件同时下载（默认 6 个）
- 支持断点续传：中断后重跑从 .part 继续
- 终端实时进度：每 5 秒刷新总进度和每个在途文件的百分比
- 仅下载 ECMWF S2S Reforecast；已存在（.nc 或 .grib）自动跳过

用法：
    python3 run_iridl_direct.py                      # 两个阶段全跑
    python3 run_iridl_direct.py --phase 2            # 只跑阶段 2（5 月）
    python3 run_iridl_direct.py --workers 8          # 8 个文件并发
    python3 run_iridl_direct.py --phase 2 --variable TMAX --limit 1  # 冒烟测试
    python3 run_iridl_direct.py --dry-run            # 只列出任务（不写硬盘）
"""

import argparse
import collections
import importlib.util
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent

LANES = {
    "reforecast": ROOT / "down_iridl.py",
}

PHASES = [
    {
        "id": 1,
        "name": "阶段1  6-9月  回报 PRE/TMAX/T2M",
        "start": datetime(2025, 6, 1),
        "end": datetime(2025, 9, 30),
        "variables": ["PRE", "TMAX", "T2M"],
    },
    {
        "id": 2,
        "name": "阶段2  5月  回报 PRE/TMAX/T2M/U/V/W/Q/GHT",
        "start": datetime(2025, 5, 1),
        "end": datetime(2025, 5, 31),
        "variables": ["PRE", "TMAX", "T2M", "U", "V", "W", "Q", "GHT"],
    },
]

WORKERS = 6
TIMEOUT = (20, 300)
MAX_RETRIES = 3
MIN_BYTES = 50 * 1024

PRINT_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()

IS_TTY = sys.stdout.isatty()
EVENTS = collections.deque(maxlen=5)


class Dashboard:
    """原地重绘的状态面板；非 TTY（管道/tee）时自动降级为低频纯文本。"""

    def __init__(self):
        self.lines = 0
        self.width = shutil.get_terminal_size((100, 20)).columns

    def draw(self, lines):
        if not IS_TTY:
            return
        lines = [line[: self.width - 1] for line in lines]
        buf = []
        if self.lines:
            buf.append(f"\033[{self.lines}A")
        for line in lines:
            buf.append("\033[2K" + line + "\n")
        for _ in range(self.lines - len(lines)):
            buf.append("\033[2K\n")
        sys.stdout.write("".join(buf))
        sys.stdout.flush()
        self.lines = max(self.lines, len(lines))

    def finish(self):
        if IS_TTY and self.lines:
            sys.stdout.write("\n")
            sys.stdout.flush()


def emit_event(msg: str):
    EVENTS.append(msg)
    if not IS_TTY:
        log(msg)


def log(msg: str):
    with PRINT_LOCK:
        print(msg, flush=True)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"iri_{path.stem}_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return mod


def apply_phase(mod, phase, variables, reverse):
    mod.START_DATE = phase["start"]
    mod.END_DATE = phase["end"]
    invalid = sorted(set(variables) - set(mod.AVAILABLE_DATASETS))
    if invalid:
        raise ValueError(f"不支持的变量：{invalid}；可选：{list(mod.AVAILABLE_DATASETS)}")
    mod.DATASETS = [mod.AVAILABLE_DATASETS[name] for name in variables]
    if reverse and hasattr(mod, "daterange_all_days") and hasattr(mod, "REVERSE_DATES"):
        mod.REVERSE_DATES = True
    return mod


def existing_twin(path: Path) -> bool:
    if path.exists() and path.stat().st_size > 0:
        return True
    for ext in (".grib", ".nc"):
        twin = path.with_suffix(ext)
        if twin.exists() and twin.stat().st_size > 0:
            return True
    return False


def download_one(session, task):
    out_path = Path(task.output_dir) / task.output_file
    part_path = out_path.with_suffix(out_path.suffix + ".part")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, MAX_RETRIES + 1):
        done = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Accept-Encoding": "identity"}
        if done:
            headers["Range"] = f"bytes={done}-"

        # IRIDL 是“先算完整个文件再吐数据”，大文件可能几十秒一个字节都不回。
        # 这里先登记为在途，监控里显示“等待响应”，避免看起来像卡死。
        with STATE_LOCK:
            STATE["active"][task.output_file] = (0, 0, 0.0)

        try:
            with session.get(
                task.url, headers=headers, stream=True, timeout=TIMEOUT, allow_redirects=True
            ) as r:
                if r.status_code == 302 or "/auth/login" in r.url:
                    raise AuthError("被重定向到登录页，key 无效或未接受 S2S 条款")
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")

                # IRIDL 出错时仍返回 200 + HTML 错误页，必须靠 content-type 拦下来。
                ctype = (r.headers.get("Content-Type") or "").lower()
                if "netcdf" not in ctype:
                    body = r.raw.read(2000).decode("utf-8", "replace")
                    msg = re.sub(r"<[^>]+>", " ", body)
                    msg = re.sub(r"\s+", " ", msg).strip()
                    msg = msg.split("Message")[-1].strip()[:120]
                    raise RuntimeError(f"非 NetCDF（{ctype}）{msg}")

                if r.status_code == 200:
                    done = 0
                    mode = "wb"
                else:
                    mode = "ab"

                total = done + int(r.headers.get("Content-Length", 0))
                start_ts = time.monotonic()
                start_bytes = done

                with open(part_path, mode) as f:
                    for chunk in r.iter_content(256 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        elapsed = max(time.monotonic() - start_ts, 1e-6)
                        with STATE_LOCK:
                            STATE["active"][task.output_file] = (
                                done,
                                total,
                                (done - start_bytes) / elapsed,
                            )

            if total and done != total:
                raise RuntimeError(f"大小不符 {done}/{total}")
            if done < MIN_BYTES:
                raise RuntimeError(f"文件过小 {done} 字节，疑似错误页")

            os.replace(part_path, out_path)
            return True, None

        except AuthError as e:
            return False, str(e)
        except Exception as e:  # noqa: BLE001
            if attempt == MAX_RETRIES:
                return False, repr(e)
            time.sleep(2 * attempt)

    return False, "unknown"


class AuthError(RuntimeError):
    pass


STATE = {"done": 0, "failed": 0, "bytes": 0, "active": {}, "failures": []}


def monitor(stop_event, total_tasks, started_at, dash):
    last_bytes = 0
    last_ts = time.monotonic()
    last_plain = 0.0
    while not stop_event.wait(1.0):
        now = time.monotonic()
        with STATE_LOCK:
            done, failed, total_bytes = STATE["done"], STATE["failed"], STATE["bytes"]
            active = dict(STATE["active"])
        rate = (total_bytes - last_bytes) / max(now - last_ts, 1e-6)
        last_bytes, last_ts = total_bytes, now

        finished = done + failed
        pct = finished / total_tasks * 100 if total_tasks else 0
        elapsed = now - started_at
        eta = ""
        if finished:
            eta = f"  剩余 ~{(total_tasks - finished) * elapsed / finished / 60:.0f} 分钟"

        header = (
            f"完成 {done}/{total_tasks} ({pct:5.1f}%)  失败 {failed}  "
            f"已下 {total_bytes / 1024 / 1024:7.1f} MB  {rate / 1024:5.0f} KB/s{eta}"
        )

        if IS_TTY:
            lines = [header, "─" * max(len(header), 40)]
            for name, (d, t, sp) in list(active.items())[:10]:
                if t == 0:
                    lines.append(f"  ⏳ {name}   等待响应（IRIDL 生成中）")
                else:
                    p = d / t * 100 if t else 0
                    filled = int(p / 5)
                    bar = "█" * filled + "░" * (20 - filled)
                    lines.append(
                        f"  {bar} {p:5.1f}%  {name}  "
                        f"{d / 1024 / 1024:.1f}/{t / 1024 / 1024:.1f} MB  "
                        f"{sp / 1024:.0f} KB/s"
                    )
            if EVENTS:
                lines.append("─" * max(len(header), 40))
                lines.extend(f"  {e}" for e in EVENTS)
            dash.draw(lines)
        elif now - last_plain >= 30:
            log(f"[{time.strftime('%H:%M:%S')}] {header}")
            last_plain = now


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=[1, 2])
    ap.add_argument("--lane", choices=["reforecast"], default="reforecast",
                    help="为兼容旧命令而保留；只能使用 reforecast")
    ap.add_argument("--variable", nargs="*")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reverse", action="store_true", help="起报日期倒序")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    try:
        config_mod = load_module(LANES["reforecast"])
        # dry-run 只生成任务，不需要认证密钥。
        key = (
            config_mod.parse_iri_key(config_mod.IRI_ACCESS_KEY)
            if not args.dry_run else ""
        )
    except Exception as e:
        print(f"读取 IRI key 失败：{e}", file=sys.stderr)
        return 2

    if not args.dry_run:
        try:
            config_mod.ensure_download_volume()
        except Exception as e:
            print(f"下载目录检查失败：{e}", file=sys.stderr)
            return 2

    phases = [p for p in PHASES if args.phase is None or p["id"] == args.phase]
    lanes = ["reforecast"]  # 始终只下载回报资料，禁止实时预测通道

    all_tasks = []
    for phase in phases:
        variables = args.variable or phase["variables"]
        log(f"\n=== {phase['name']} | 变量 {'/'.join(variables)}")
        for lane in lanes:
            mod = load_module(LANES[lane])
            apply_phase(mod, phase, variables, args.reverse)
            tasks = mod.build_all_tasks()
            if args.reverse:
                tasks = list(reversed(tasks))
            log(f"  {lane}: {len(tasks)} 个任务")
            all_tasks.extend(tasks)

    todo = []
    skipped = 0
    for t in all_tasks:
        if existing_twin(Path(t.output_dir) / t.output_file):
            skipped += 1
            continue
        todo.append(t)

    log(f"\n总任务 {len(all_tasks)}，已存在跳过 {skipped}，待下载 {len(todo)}")
    if args.limit:
        todo = todo[: args.limit]
        log(f"--limit 生效，本次只下 {len(todo)} 个")

    if args.dry_run:
        for t in todo[:10]:
            log(f"{Path(t.output_dir) / t.output_file}")
        log("dry-run 结束")
        return 0

    if not todo:
        log("没有需要下载的任务")
        return 0

    session_local = threading.local()

    def worker(task):
        session = getattr(session_local, "s", None)
        if session is None:
            session = requests.Session()
            session.cookies.set(
                "__dlauth_id", key, domain="iridl.ldeo.columbia.edu", path="/"
            )
            session_local.s = session

        ok, err = download_one(session, task)
        with STATE_LOCK:
            if ok:
                STATE["done"] += 1
                size = (Path(task.output_dir) / task.output_file).stat().st_size
                STATE["bytes"] += size
            else:
                STATE["failed"] += 1
                STATE["failures"].append((task.output_file, err))
            STATE["active"].pop(task.output_file, None)
        if ok:
            emit_event(f"OK   {task.output_file}")
        else:
            emit_event(f"FAIL {task.output_file}  {err}")

    started_at = time.monotonic()
    stop_event = threading.Event()
    dash = Dashboard()
    mon = threading.Thread(
        target=monitor, args=(stop_event, len(todo), started_at, dash), daemon=True
    )
    mon.start()

    auth_error = None
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(worker, t) for t in todo]
        for f in futures:
            f.result()
            with STATE_LOCK:
                for _name, err in STATE["failures"]:
                    if err and "登录页" in err:
                        auth_error = err
            if auth_error:
                break

    stop_event.set()
    mon.join(timeout=2)
    dash.finish()

    wall = time.monotonic() - started_at
    log(
        f"结束：成功 {STATE['done']}，失败 {STATE['failed']}，"
        f"共 {STATE['bytes'] / 1024 / 1024:.1f} MB，耗时 {wall / 60:.1f} 分钟"
    )
    if STATE["failures"]:
        log("失败清单（重跑会自动续传）：")
        for name, err in STATE["failures"][:50]:
            log(f"  {name}  {err}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
