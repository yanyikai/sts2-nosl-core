"""Benchmark independent Ironclad A10 episodes on one Inspire CPU node."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time
import traceback


ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
HERE = Path(__file__).resolve().parent
MODEL = "weights/IRONCLAD-S49-v41954-ema.pt"
INPUTS = (MODEL, "original/spirenet-2.1/host/game/sts2.dll",
          "original/spirenet-2.1/host/out/bin/SpireHost/release/SpireHost.dll",
          "original/spirenet-2.1/host/out/bin/SpireHost/release/SpireHost.Obs.dll",
          "original/veteran-profile.json")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def create_panel(base, root, n, workers, reuse):
    root.mkdir(parents=True, exist_ok=False)
    (root / "rows").mkdir()
    if reuse:
        config = json.loads((reuse / "config.json").read_text())
        for name, size in (("panel", n), ("warmup", workers)):
            items = load_panel(reuse, name, config[name + "_sha256"])
            if len(items) != size:
                raise ValueError(f"Expected {size} seeds in the frozen {name}")
            (root / f"{name}.txt").write_bytes((reuse / f"{name}.txt").read_bytes())
        return
    used = set()
    for path in (base / "panel/formal.txt", base / "panel/pilot.txt"):
        used.update(path.read_text(encoding="utf-8-sig").splitlines())
    result = []
    while len(result) < n + workers:
        seed = "".join(secrets.choice(ALPHABET) for _ in range(12))
        if seed not in used:
            used.add(seed)
            result.append(seed)
    for name, items in (("panel", result[:n]), ("warmup", result[n:])):
        (root / f"{name}.txt").write_text("\n".join(items) + "\n", encoding="ascii")


def load_panel(root, name, expected):
    path = root / f"{name}.txt"
    if sha(path) != expected:
        raise ValueError(f"{name} digest changed")
    seeds = path.read_text(encoding="ascii").splitlines()
    if len(set(seeds)) != len(seeds) or any(not re.fullmatch(f"[{ALPHABET}]{{12}}", s) for s in seeds):
        raise ValueError(f"Invalid {name} file")
    return seeds


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def worker(base, root, rank):
    meta = json.loads((root / "config.json").read_text())
    os.sched_setaffinity(0, {meta["cpus"][rank]})
    seeds = load_panel(root, "panel", meta["panel_sha256"])
    warm = load_panel(root, "warmup", meta["warmup_sha256"])
    from original import make_original
    from simulator import make_simulator
    engines = {"original": make_original(base), "sim": make_simulator(base)}
    order = tuple(engines)
    for name in (order if rank % 2 == 0 else reversed(order)):
        result = engines[name](warm[rank])
        if result["outcome"] not in ("win", "loss"):
            raise RuntimeError(f"Warmup failed for {name}")
        print("warmup", rank, name, result, flush=True)
    count = len(meta["cpus"])
    with (root / "rows" / f"{rank}.jsonl").open("x", buffering=1) as log:
        for i in range(rank, len(seeds), count):
            for name in (order if (i // count + rank) % 2 == 0 else reversed(order)):
                start = time.perf_counter()
                try:
                    result = engines[name](seeds[i])
                except Exception as exc:
                    traceback.print_exc()
                    result = dict(outcome="error", seconds=time.perf_counter() - start, error=str(exc))
                log.write(json.dumps(dict(index=i, seed=seeds[i], engine=name, **result)) + "\n")
                os.fsync(log.fileno())
                print(i, name, result.get("outcome"), result.get("steps"), flush=True)


def launch(args):
    base, root = args.base, args.root
    available = sorted(os.sched_getaffinity(0))
    if not 1 <= args.workers <= min(len(available), args.games):
        raise ValueError("Invalid number of CPU workers")
    create_panel(base, root, args.games, args.workers, args.reuse_panel)
    # Spread workers over distinct physical cores, on hosts with or without SMT.
    cpus, physical = [], set()
    for cpu in available:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = (topo / "thread_siblings_list").read_text().strip()
        if key not in physical:
            cpus.append(cpu)
            physical.add(key)
        if len(cpus) == args.workers:
            break
    if len(cpus) != args.workers:
        raise ValueError("Insufficient independent physical CPU cores")
    probe = Path(os.environ.get("STS2_TIMING_PROBE", base / "build/tag/PolicyProbe.dll")).resolve(strict=True)
    files = (*INPUTS, str(probe.relative_to(base)), str(probe.with_name("Sts2Sim.Core.dll").relative_to(base)))
    inputs = {p: sha(base / p) for p in files}
    meta = dict(cpus=cpus, node=os.uname().nodename, games=args.games, inputs=inputs,
                panel_sha256=sha(root / "panel.txt"), warmup_sha256=sha(root / "warmup.txt"),
                code={p.name: sha(p) for p in sorted(HERE.glob("*.py"))})
    write_json(root / "config.json", meta)
    torch_lib = base / "venv/lib/python3.12/site-packages/torch/lib"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               DOTNET_ROOT=str(base / "dotnet"), DOTNET_ROOT_X64=str(base / "dotnet"),
                DOTNET_PROCESSOR_COUNT="1", STS2_TIMING_PROBE=str(probe), PATH=str(base / "dotnet") + ":" + os.environ["PATH"],
               LD_LIBRARY_PATH=":".join((str(torch_lib), str(base / "runtime-libs/icu73"), os.getenv("LD_LIBRARY_PATH", ""))),
               PYTHONUNBUFFERED="1")
    processes = []
    for rank in range(args.workers):
        with (root / f"worker{rank}.log").open("x") as log:
            cmd = [sys.executable, "-B", str(HERE / "run.py"), "--base", str(base), "--root", str(root), "--rank", str(rank)]
            processes.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in processes]
    write_json(root / "exit.json", dict(codes=codes, inputs_unchanged=all(sha(base / p) == h for p, h in inputs.items())))
    from summarize import summarize
    summary = summarize(root, root / "public")
    return int(any(codes) or not summary["all_natural"] or not all(sha(base / p) == h for p, h in inputs.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True, help="New private experiment directory")
    p.add_argument("--games", type=int, default=24)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--reuse-panel", type=Path, help="Reuse the checked panel and warmup files from an earlier timing run")
    p.add_argument("--rank", type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if sys.platform != "linux":
        p.error("Run on Inspire Linux")
    os.umask(0o077)
    a.base = a.base.resolve(strict=True)
    a.root = a.root.resolve()
    if a.rank is None:
        sys.exit(launch(a))
    worker(a.base, a.root, a.rank)
