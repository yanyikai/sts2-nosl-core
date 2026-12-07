"""CPU BF16 natural-trajectory replay on the existing Inspire v2.1 kit.

Use --limit 4 --workers 4 for a train-only smoke run in its own root.
Separate characters can share --out-dir. Each character is published once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from collect_arrival_only import CHARS, MANIFEST_SHA256, arrival_source, manifests, only_once, validate


def cpu_source(source: str) -> str:
    cpu = '                act = choose_actions(m, [f], [hist], [cyc])[0]'
    rpc = '                act = choose_actions_rpc(m, [f], [hist], [cyc], gpu_conn, timers)[0]'
    if 'torch.autocast("cpu", dtype=torch.bfloat16)' not in source or rpc in source:
        raise ValueError("expected the v2.1 CPU BF16 collector")
    # Normalize just the patch boundary and restore the exact CPU policy call.
    patched = only_once(arrival_source(only_once(source, cpu, rpc)), rpc, cpu)
    # Pool.imap_unordered raises worker errors directly, unlike the GPU queue.
    patched = only_once(patched, "    done_shards = 0", "    n_errors = 0\n    done_shards = 0")
    patched = only_once(patched, '        "new_fights": tot_fights,',
                        '        "new_fights": tot_fights,\n        "n_errors": n_errors,')
    compile(patched, "<arrival-cpu>", "exec")
    return patched


def expand_batches(work: Path, seeds: list[dict], size: int):
    """Normalize multi-seed host batches to the same one-seed audit format."""
    if size == 1:
        return
    shards = work / "arrival_shards"
    batches = work / "batch_shards"
    shards.rename(batches)
    shards.mkdir()
    for offset in range(0, len(seeds), size):
        batch = batches / f"v21_arr_{offset // size:04d}.jsonl"
        rows = {seed["reset_int"]: [] for seed in seeds[offset:offset + size]}
        with batch.open("rb") as fp:
            for line in fp:
                rows[json.loads(line)["seed_int"]].append(line)
        for i, lines in enumerate(rows.values(), offset):
            (shards / f"v21_arr_{i:04d}.jsonl").write_bytes(b"".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v21", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--char", choices=CHARS, nargs="+", default=CHARS)
    ap.add_argument("--workers", type=int, default=50)
    ap.add_argument("--shard-size", type=int, default=1)
    ap.add_argument("--limit", type=int, help="smoke only, first N train seeds per character")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if (args.workers < 1 or args.shard_size < 1 or len(set(args.char)) != len(args.char)
            or (args.limit is not None and args.limit < 1)):
        ap.error("require positive workers, shard size and limit, distinct characters")
    root, output = args.v21.resolve(), args.out_dir.resolve()
    frozen = manifests(root)
    source = cpu_source((root / "kit/collect_v21_truth.py").read_text(encoding="utf-8-sig"))
    if args.check_only:
        print("Frozen manifests and CPU BF16 source validated", {c: len(v) for c, v in frozen.items()})
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", KMP_BLOCKTIME="0", TORCH_COMPILE_DISABLE="1")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    for char in args.char:
        dest = output / f"v21_truth_{char.lower()}"
        if dest.exists():
            raise FileExistsError(dest)
        work = output / f".{char}.partial"
        work.mkdir(mode=0o700, exist_ok=False)
        seeds = frozen[char]
        if args.limit is not None:
            seeds = [item for item in seeds if item["split"] == "train"][:args.limit]
        script, manifest = work / "arrival_cpu.py", work / "selection.json"
        script.write_text(source, encoding="utf-8")
        manifest.write_text(json.dumps({"character": char, "seeds": seeds}), encoding="utf-8")
        subprocess.run([sys.executable, "-u", str(script), "--char", char,
                        "--mode", "v21_ironclad" if char == "IRONCLAD" else "v21_full",
                        "--manifest", str(manifest), "--out-dir", str(work),
                        "--workers", str(args.workers), "--shard-size", str(args.shard_size)],
                       check=True, env=env)
        expand_batches(work, seeds, args.shard_size)
        audit = dict(validate(work, char, seeds), character=char, device="cpu", dtype="bfloat16",
                     workers=args.workers, shard_size=args.shard_size, train_only_smoke=args.limit is not None,
                     manifest_sha256=MANIFEST_SHA256, collector_sha256=hashlib.sha256(script.read_bytes()).hexdigest())
        (work / "verified.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        work.rename(dest)
        print("[VERIFIED]", audit, flush=True)


if __name__ == "__main__":
    main()
