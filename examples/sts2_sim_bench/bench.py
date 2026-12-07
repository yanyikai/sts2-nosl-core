"""Compare warm single-process and multiprocess sts2-sim on identical Ironclad A0 seeds."""

import argparse
import collections
import hashlib
import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run_batch(dotnet, dll, seeds, workers):
    processes = []
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for _ in range(workers):
            processes.append(subprocess.Popen(
                [dotnet, dll], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            ))
        handshakes = [pool.submit(p.stdout.readline) for p in processes]
        ready = [future.result(timeout=180) for future in handshakes]
        if any(line.strip() != b"READY" for line in ready):
            raise RuntimeError(f"Worker warm-up failed: {ready!r}")
        shards = [json.dumps(seeds[i::workers]).encode() + b"\n" for i in range(workers)]
        start = time.perf_counter()
        jobs = [pool.submit(p.communicate, shard, timeout=600)
                for p, shard in zip(processes, shards)]
        streams = [job.result() for job in jobs]
        elapsed = time.perf_counter() - start
        if any(p.returncode for p in processes):
            raise RuntimeError(f"Worker exit codes: {[p.returncode for p in processes]}")
        rows = [json.loads(line) for stdout, _ in streams for line in stdout.splitlines()]
        rows.sort(key=lambda r: r["index"])
        if [r["index"] for r in rows] != seeds:
            raise RuntimeError("Workers returned missing or duplicate seeds.")
        return elapsed, rows
    finally:
        for p in processes:
            if p.poll() is None:
                p.kill()
            p.wait()
        pool.shutdown(wait=True)


def bench(args):
    baseline = None
    seeds = list(range(args.seeds))
    measurements = []
    for repeat in range(args.repeats):
        order = args.workers if repeat % 2 == 0 else reversed(args.workers)
        for workers in order:
            elapsed, rows = run_batch(args.dotnet, args.dll, seeds, workers)
            if baseline is None:
                baseline = rows
            counts = collections.Counter(r["outcome"] for r in rows)
            finished = counts["Victory"] + counts["PlayerDefeated"]
            decisions = sum(r.get("combat", 0) for r in rows)
            mismatches = [r["index"] for r, ref in zip(rows, baseline) if r != ref]
            item = dict(
                repeat=repeat + 1, workers=workers, seconds=elapsed, outcomes=counts,
                completed_per_second=finished / elapsed,
                combat_choices_per_second=decisions / elapsed,
                different_seeds=mismatches,
                sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            )
            print(json.dumps(item), flush=True)
            measurements.append(item)
    medians = {
        n: statistics.median(m["completed_per_second"] for m in measurements if m["workers"] == n)
        for n in args.workers
    }
    report = dict(seeds=args.seeds, warmup_per_worker=8, measurements=measurements,
                  median_completed_per_second=medians, baseline_rows=baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Median completed runs/s:", json.dumps(medians))
    return all(
        not m["different_seeds"]
        and set(m["outcomes"]) <= {"PlayerDefeated", "Victory"}
        for m in measurements
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dotnet", required=True)
    parser.add_argument("--dll", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, default=192)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if (args.seeds < 1 or args.repeats < 1 or args.workers[0] != 1
            or any(w < 1 or w > args.seeds for w in args.workers)
            or len(args.workers) != len(set(args.workers))):
        parser.error("Start with one worker, keep distinct worker counts within the seed count, and use positive repeats.")
    if not bench(args):
        raise SystemExit("At least one seed diverged or failed to reach a normal terminal state; see the report.")
