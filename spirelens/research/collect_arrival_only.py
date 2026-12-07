"""Replay only natural A10 trajectories from the frozen v2.1 manifests on Inspire.

Place beside upgrade_arrival_collector.py. Example on the existing Linux image:
python3 -u collect_arrival_only.py --v21 "$V21" --out-dir "$NEW" --workers 20

--limit N selects only the first N train seeds per requested character for a
smoke run. The original kit and all existing datasets remain untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from upgrade_arrival_collector import upgrade_source


CHARS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
# Ordered reset integers, splits and base36 representations from the six v2.1 manifests.
MANIFEST_SHA256 = "6680289c63c65c980f5485c2d5eb1d506ecfd1bb0866466c3d4d73f968ee4eb6"


def manifests(v21: Path):
    result = {}
    seen = set()
    for char in CHARS:
        path = v21 / "data" / "manifests" / f"{char}_v21_manifest.json"
        doc = json.loads(path.read_bytes())
        rows = doc["seeds"]
        counts = Counter(row["split"] for row in rows)
        if (doc["character"] != char or doc["n_total"] != len(rows)
                or counts != {k: doc[f"n_{k}"] for k in ("train", "val", "test")}):
            raise ValueError(f"manifest metadata mismatch for {char}")
        for row in rows:
            key = row["reset_int"]
            if key in seen or int(row["seed"], 36) != key:
                raise ValueError(f"duplicate or invalid seed in {char}")
            seen.add(key)
        result[char] = rows
    raw = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("v2.1 seed or split differs from the audited snapshot")
    return result


def only_once(source: str, old: str, new: str):
    if source.count(old) != 1:
        raise ValueError(f"unexpected v2.1 collector layout near {old[:60]!r}")
    return source.replace(old, new)


def arrival_source(source: str) -> str:
    """Keep the original tokenization, argmax, action history and deck-cache updates."""
    src = upgrade_source(source)
    # Retain the anchor's deck-cache update. Excise the entire fork/CRN job builder.
    start = '                    base_sid = f"v21_'
    stop = '                act = choose_actions_rpc(m, [f], [hist], [cyc], gpu_conn, timers)[0]'
    if src.count(start) != 1 or src.count(stop) != 1:
        raise ValueError("unrecognized v2.1 GPU collector")
    before, rest = src.split(start)
    forks, after = rest.split(stop)
    if ("run_fork_deck_batch(" not in forks or "records.extend(rec_templates)" not in forks
            or "base_st, deck_cache = extract_state_dict(" not in before):
        raise ValueError("unexpected fork boundary")
    src = before + stop + after
    if src.count("run_fork_deck_batch(") != 1 or "def run_fork_deck_batch(" not in src:
        raise ValueError("unexpected extra fork calls")
    # No truth shards, even empty placeholders. A new output directory is mandatory.
    left = '    tmp = out_path.with_suffix(".tmp")'
    right = '    if arrival_shard_path_str and arrival_rows:'
    if src.count(left) != 1 or src.count(right) != 1:
        raise ValueError("unrecognized output block")
    src = src[:src.index(left)] + src[src.index(right):]
    src = only_once(src, '            while steps < 2400:', '            while steps <= 20_000:')
    src = only_once(src, '                    run_won = 1 if int(tf.result) == int(Result.WIN) else 0',
                    '''                    from spire.schema import TerminalReason
                    reason = int(tf.gvals[G.TERMINAL_REASON])
                    if (reason, int(tf.result)) not in ((TerminalReason.WIN, Result.WIN),
                                                       (TerminalReason.DEATH, Result.LOSS)):
                        raise ValueError(f"non-natural terminal {reason}, result {tf.result}")
                    run_won = int(reason == TerminalReason.WIN)''')
    src = only_once(src, '''                if mt != int(S["MsgType"].OBS):
                    break''', '''                if mt != int(S["MsgType"].OBS) or steps >= 20_000:
                    raise ValueError("unexpected frame or decision cap before terminal")''')
    src = only_once(src, '                        public_run = f.pub_run',
                    '''                        public_run = f.pub_run
                        if public_run is None or not len(public_run) or public_run.shape[1] <= int(PubRunCol.LAST_ELITE_ENCOUNTER):
                            raise ValueError("missing public run observation")''')
    src = only_once(src, '                gv = f.gvals\n                kind_v = int(f.kind)',
                    '''                if len(f.table(Table.SEATS)) != 1:
                    raise ValueError("missing solo seat observation")
                gv = f.gvals
                kind_v = int(f.kind)''')
    src = only_once(src, '    arr_out = out_dir / "arrival_hp_dataset.jsonl"',
                    '''    if n_errors or done_shards != n_shards or active_seeds != len(seeds) or tot_fights or tot_recs:
        raise RuntimeError(f"incomplete replay: {active_seeds}/{len(seeds)} seeds, {n_errors} errors")
    arr_out = out_dir / "arrival_hp_dataset.jsonl"''')
    compile(src, "<arrival-only>", "exec")
    return src


def validate(folder: Path, char: str, seeds: list[dict]):
    """Require one nonempty shard per planned seed and an identical, ordered merge."""
    summary = json.loads((folder / "collection_summary.json").read_bytes())
    if (summary["character"] != char or summary["n_seeds"] != len(seeds)
            or summary["n_errors"] or summary["new_fights"] or summary["new_records"]):
        raise ValueError(f"{char}: incomplete or contaminated replay")
    shards = sorted((folder / "arrival_shards").glob("*.jsonl"))
    if len(shards) != len(seeds) or not seeds:
        raise ValueError(f"{char}: missing or extra arrival shard")
    counts = Counter()
    digest = hashlib.sha256()
    with (folder / "arrival_hp_dataset.jsonl").open("rb") as merged:
        for i, (file, item) in enumerate(zip(shards, seeds)):
            if file.name != f"v21_arr_{i:04d}.jsonl" or not file.stat().st_size:
                raise ValueError(f"{char}: invalid shard {i}")
            seq = Counter()
            outcomes = {}
            with file.open("rb") as rows:
                for line in rows:
                    if merged.readline() != line:
                        raise ValueError(f"merge mismatch at {file}")
                    digest.update(line)
                    row = json.loads(line)
                    act, key = row["act_index"], item["reset_int"]
                    sid = f"arrival_{char}_{key}_{act}_{seq[act]}"
                    if (row["state_id"] != sid or row["seed_int"] != key
                            or row["split"] != item["split"] or row["character"] != char):
                        raise ValueError(f"identity or split mismatch at {file}")
                    seq[act] += 1
                    if (act not in (0, 1, 2) or not row["act_name"] or row["act_floor"] > 15
                            or not row["deck"] or row["max_hp"] <= 0 or row["hp"] < 0
                            or row["max_energy"] <= 0 or not isinstance(row["last_elite_encounter"], str)
                            or any(row[k] < 0 for k in ("total_floor", "combats_won", "elites_won", "bosses_won"))):
                        raise ValueError(f"invalid public state at {file}")
                    y = row["reached_boss"], row["boss_door_hp"], row["act_won"], row["run_won"]
                    if (any(v not in (0, 1) for v in (y[0], y[2], y[3])) or y[1] < 0
                            or bool(y[0]) != (y[1] > 0) or outcomes.setdefault(act, y) != y
                            or outcomes.setdefault("run", y[3]) != y[3]):
                        raise ValueError(f"invalid or inconsistent outcome at {file}")
                    counts[row["split"]] += 1
        if merged.read(1) or sum(counts.values()) != summary["total_arrival_rows"]:
            raise ValueError(f"{char}: inconsistent merge count")
    return {"n_seeds": len(seeds), "rows": dict(counts), "sha256": digest.hexdigest()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v21", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--char", choices=CHARS, nargs="+", default=CHARS)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--limit", type=int, help="smoke only, train seeds per character")
    ap.add_argument("--check-only", action="store_true", help="validate the kit and manifests without importing the collector")
    args = ap.parse_args()
    if args.workers <= 0 or len(set(args.char)) != len(args.char) or (args.limit is not None and args.limit <= 0):
        ap.error("require positive workers and limit, distinct characters")
    root = args.v21.resolve()
    frozen = manifests(root)
    src = arrival_source((root / "kit/collect_v21_truth_gpu.py").read_text(encoding="utf-8-sig"))
    if args.check_only:
        print("Frozen v2.1 manifests and arrival-only source validated", {c: len(v) for c, v in frozen.items()})
        return
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    script = output / "arrival_gpu.py"
    script.write_text(src, encoding="utf-8")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               KMP_BLOCKTIME="0", TORCH_COMPILE_DISABLE="1")
    audit = {"manifest_sha256": MANIFEST_SHA256, "collector_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
             "train_only_smoke": args.limit is not None, "device": args.device, "workers": args.workers, "characters": {}}
    for char in args.char:
        seeds = frozen[char]
        if args.limit is not None:
            seeds = [item for item in seeds if item["split"] == "train"][:args.limit]
        manifest = output / f"{char}_selection.json"
        manifest.write_text(json.dumps({"character": char, "seeds": seeds}), encoding="utf-8")
        work = output / f".{char}.partial"
        subprocess.run([sys.executable, "-u", str(script), "--char", char,
                        "--mode", "v21_ironclad" if char == "IRONCLAD" else "v21_full",
                        "--manifest", str(manifest), "--out-dir", str(work),
                        "--workers", str(args.workers), "--shard-size", "1", "--device", args.device],
                       check=True, env=env)
        audit["characters"][char] = validate(work, char, seeds)
        print("[VERIFIED]", char, audit["characters"][char], flush=True)
        work.rename(output / f"v21_truth_{char.lower()}")
    (output / "verified.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
