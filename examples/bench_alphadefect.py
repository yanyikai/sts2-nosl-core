"""Time AlphaDefect's real-game serve protocol with a uniform legal-action policy."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time


HEADER = struct.Struct("<16i")  # shared prefix of game-v0.111.0 observation formats 19–23


def sum_peak_rss(processes):
    """Sum OS-recorded process peaks after timing. Shared pages can appear more than once."""
    if sys.platform == "win32":
        powershell = shutil.which("powershell.exe")
        if not powershell:
            return None
        process_ids = ",".join(str(p.pid) for p in processes)
        command = f"(Get-Process -Id {process_ids} -ErrorAction Stop | Measure-Object PeakWorkingSet64 -Sum).Sum"
        value = subprocess.check_output([powershell, "-NoProfile", "-Command", command], timeout=10)
        return int(value.strip())
    if sys.platform.startswith("linux"):
        peak_bytes = 0
        for process in processes:
            status = Path(f"/proc/{process.pid}/status").read_text()
            kb = next(line.split()[1] for line in status.splitlines() if line.startswith("VmHWM:"))
            peak_bytes += int(kb) * 1024
        return peak_bytes
    return None


def request(process, message):
    process.stdin.write(json.dumps(message).encode("ascii") + b"\n")
    process.stdin.flush()
    prefix = process.stdout.read(4)
    if len(prefix) != 4:
        raise EOFError("engine closed the pipe before sending a frame")
    length, = struct.unpack("<i", prefix)
    if not 4 <= length <= 32 * 1024 * 1024:
        raise ValueError(f"invalid frame length {length}")
    body = process.stdout.read(length)
    if len(body) != length:
        raise EOFError("incomplete response")
    version, = struct.unpack_from("<i", body)
    if version == -1:
        raise ValueError(body[4:].decode("utf-8", errors="replace"))
    if version != 22 or len(body) < 34 * 4:
        raise ValueError(f"invalid Ironclad observation format {version} ({length} bytes)")
    return HEADER.unpack_from(body)


def episode(process, seed, cap, timeout):
    policy = random.Random(20261202)  # independent of the game's seed
    trace = hashlib.sha256()
    steps = 0
    record = {"seed": seed, "floor": None, "hp": None}
    command = {"op": "reset", "mode": "run", "character": "IRONCLAD", "ascension": 0, "seed": seed}

    def expire():
        record["timeout"] = True
        process.kill()

    timer = threading.Timer(timeout, expire)
    timer.start()
    try:
        while True:
            h = request(process, command)
            steps += int(command["op"] == "step")
            kind, choices, done, win, floor, hp, stuck = h[1], h[3], h[4], h[5], h[7], h[8], h[15]
            record.update(floor=floor, hp=hp)
            trace.update(struct.pack("<7i", kind, choices, done, win, floor, hp, stuck))
            if stuck or kind == 0:
                status = "stuck"
                break
            if done or kind == 12:
                if not (done and kind == 12):
                    raise ValueError("inconsistent terminal frame")
                status = "win" if win else "loss"
                break
            if choices <= 0:
                raise ValueError("no actions in a nonterminal state")
            if steps >= cap:
                status = "cap"
                break
            action = policy.randrange(choices)
            trace.update(struct.pack("<i", action))
            command = {"op": "step", "action": action}
    except (OSError, EOFError, ValueError) as exc:
        status = "error"
        record["message"] = f"{type(exc).__name__}: {exc}"
    finally:
        timer.cancel()
        timer.join()
    return dict(record, status=status, steps=steps, trace=trace.hexdigest())


def measure(args, workers, repeat):
    processes = []
    receipts = []
    seeds = queue.Queue()
    for i in range(args.games):
        seeds.put(f"BENCH{i:05d}")
    env = dict(os.environ, DOTNET_ROOT=str(args.dotnet.parent), DOTNET_CLI_TELEMETRY_OPTOUT="1")
    if args.game_dir:
        env["STS2_GAME_DIR"] = str(args.game_dir.resolve())

    def start():
        p = subprocess.Popen(
            [str(args.dotnet), str(args.host), "serve"], env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log,
        )
        processes.append(p)
        warmup = episode(p, "WARMUPA", args.warmup_steps, args.timeout)
        if warmup["status"] not in ("cap", "win", "loss"):
            raise RuntimeError(f"warm-up failed: {warmup}; see {log.name}")
        return p

    def consume(p):
        while True:
            try:
                seed = seeds.get_nowait()
            except queue.Empty:
                break
            row = episode(p, seed, args.max_steps, args.timeout)
            receipts.append(row)
            if row["status"] == "error":
                # A partial binary reply cannot safely be reused for the next reset.
                break

    stderr_path = args.output.with_name(f"{args.output.stem}-{workers}w-r{repeat}.stderr")
    with stderr_path.open("wb") as log, ThreadPoolExecutor(workers) as pool:
        try:
            start_at = time.perf_counter()
            starts = [pool.submit(start) for _ in range(workers)]
            # Await all before cleanup in case one worker failed its warm-up.
            wait(starts)
            for future in starts:
                future.result()
            ready_at = time.perf_counter()
            list(pool.map(consume, processes))
            elapsed = time.perf_counter() - ready_at
            memory = None
            if args.memory:
                try:
                    memory = sum_peak_rss(processes)
                except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
                    print(f"Memory sample unavailable: {exc}", file=sys.stderr)
        finally:
            for p in processes:
                p.stdin.close()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                p.stdout.close()

    while not seeds.empty():
        receipts.append({"seed": seeds.get_nowait(), "status": "unstarted", "steps": 0})
    receipts.sort(key=lambda row: row["seed"])
    actions = sum(row["steps"] for row in receipts)
    sample = dict(workers=workers, repeat=repeat, startup_warmup_seconds=ready_at-start_at,
                  wall_seconds=elapsed, decisions=actions, decisions_per_second=actions/elapsed,
                  statuses=dict(Counter(row["status"] for row in receipts)), episodes=receipts)
    if args.memory:
        sample["sum_process_peak_rss_bytes"] = memory
    return sample


def main(args):
    report = dict(host_sha256=hashlib.sha256(args.host.read_bytes()).hexdigest(),
                  platform=sys.platform, python=sys.version.split()[0],
                  workload=dict(character="IRONCLAD", ascension=0, games=args.games,
                                step_cap=args.max_steps, warmup_steps=args.warmup_steps,
                                policy="uniform legal index, reset Random(20261202) per game"),
                  measurements=[])
    if args.game_dir:
        report["game_sha256"] = hashlib.sha256((args.game_dir / "sts2.dll").read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reference = None
    valid = True
    for repeat in range(1, args.repeats + 1):
        order = args.workers if repeat % 2 else reversed(args.workers)
        for workers in order:
            measurement = measure(args, workers, repeat)
            episodes = measurement["episodes"]
            if reference is None:
                reference = episodes
            measurement["different_episodes"] = sum(a != b for a, b in zip(reference, episodes))
            statuses = measurement["statuses"]
            valid &= not (statuses.keys() - {"loss", "win", "cap"}) and not measurement["different_episodes"]
            report["measurements"].append(measurement)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in measurement.items() if k != "episodes"}), flush=True)
    for workers in args.workers:
        rates = [r["decisions_per_second"] for r in report["measurements"] if r["workers"] == workers]
        print(f"{workers} processes: median {statistics.median(rates):.1f} decisions/s")
    return int(not valid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, type=Path, help="game-v0.111.0 Sts2Headless.dll")
    parser.add_argument("--dotnet", default=shutil.which("dotnet"), type=Path)
    parser.add_argument("--game-dir", type=Path, help="game DLL directory to override the build default")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=256)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60, help="wall-clock limit per episode")
    parser.add_argument("--memory", action="store_true", help="sum per-engine peak RSS after timing")
    parser.add_argument("--output", required=True, type=Path, help="local JSON file, with stderr logs alongside")
    args = parser.parse_args()
    if not args.dotnet or not args.dotnet.is_file() or not args.host.is_file():
        parser.error("supply an existing --dotnet and --host")
    if min(args.workers + [args.games, args.max_steps, args.repeats, args.timeout]) <= 0:
        parser.error("workers, games, max-steps, repeats, and timeout must be positive")
    if max(args.workers) > args.games or args.warmup_steps < 0 or len(args.workers) != len(set(args.workers)):
        parser.error("workers must be distinct and <= games; warmup-steps must be nonnegative")
    args.host, args.dotnet = args.host.resolve(), args.dotnet.resolve()
    sys.exit(main(args))
