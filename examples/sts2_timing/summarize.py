"""Summarize independent SpireNet runs on a paired private seed panel."""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import fmean, quantiles


ENGINES = ("original", "sim")
FIELDS = ("outcome", "seconds", "steps", "floor", "first_decision_s")
TERMINAL = ("win", "loss")


def read_results(root):
    payload = (root / "panel.txt").read_bytes()
    panel = payload.decode("utf-8-sig").splitlines()
    if not panel or any(not seed or seed.strip() != seed for seed in panel) or len(set(panel)) != len(panel):
        raise ValueError("Expected a nonempty panel of unique seed lines")
    rows = {engine: {} for engine in ENGINES}
    for path in sorted((root / "rows").glob("*.jsonl")):
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Expected an object at row {line_no}")
                engine, index = row.get("engine"), row.get("index")
                if engine not in ENGINES or type(index) is not int or not 0 <= index < len(panel):
                    raise ValueError(f"Invalid engine or panel index at row {line_no}")
                if index in rows[engine]:
                    raise ValueError(f"Duplicate {engine} run at index {index}")
                if "seed" in row and row["seed"] != panel[index]:
                    raise ValueError(f"Seed conflicts with panel at {engine} index {index}")
                rows[engine][index] = public_row(row, index)
    return len(panel), hashlib.sha256(payload).hexdigest(), rows


def public_row(row, index):
    result = {key: row.get(key) for key in FIELDS}
    terminal = result["outcome"] in TERMINAL
    if not terminal and result["outcome"] != "error":
        raise ValueError(f"Invalid outcome at index {index}")
    for field in ("seconds", "first_decision_s"):
        value = result[field]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid {field} at index {index}")
    for field in ("steps", "floor"):
        value = result[field]
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"Invalid {field} at index {index}")
    if terminal and (not result["seconds"] or not result["steps"]):
        raise ValueError(f"Missing positive completion time or steps at index {index}")
    first, total = result["first_decision_s"], result["seconds"]
    if first is not None and total is not None and first > total:
        raise ValueError(f"First decision after end at index {index}")
    return result


def describe(rows, panel_size):
    complete = [row for row in rows.values() if row["outcome"] in TERMINAL]
    total_steps = sum(row["steps"] for row in complete)
    result = {
        "recorded": len(rows), "completed": len(complete), "missing": panel_size - len(rows),
        "win": sum(row["outcome"] == "win" for row in complete),
        "loss": sum(row["outcome"] == "loss" for row in complete),
        "error": len(rows) - len(complete),
        "total_seconds_per_step": sum(row["seconds"] for row in complete) / total_steps if total_steps else None,
    }
    for field in ("seconds", "steps", "floor", "first_decision_s"):
        values = [row[field] for row in complete if row[field] is not None]
        result["mean_" + field] = fmean(values) if values else None
        result[field + "_n"] = len(values)
    return result


def describe_pairs(rows):
    matched = sorted(rows["original"].keys() & rows["sim"].keys())
    pairs = [(rows["original"][i]["seconds"], rows["sim"][i]["seconds"]) for i in matched
             if all(rows[engine][i]["outcome"] in TERMINAL for engine in ENGINES)]
    n = len(pairs)
    result = {"both_recorded": len(matched), "both_completed": n}
    original = sum(x for x, _ in pairs)
    sim = sum(y for _, y in pairs)
    result.update(original_mean_seconds=original / n if n else None, sim_mean_seconds=sim / n if n else None,
                  original_over_sim=original / sim if n else None,
                  mean_difference_original_minus_sim_s=(original - sim) / n if n else None,
                  paired_bootstrap_95=None)
    if n >= 8:
        rng = random.Random(20261203)
        ratios, differences = [], []
        for _ in range(10000):
            sample = rng.choices(pairs, k=n)
            original = sum(x for x, _ in sample)
            sim = sum(y for _, y in sample)
            ratios.append(original / sim)
            differences.append((original - sim) / n)
        ratio_q = quantiles(ratios, n=40, method="inclusive")
        diff_q = quantiles(differences, n=40, method="inclusive")
        result["paired_bootstrap_95"] = {
            "draws": 10000, "original_over_sim": [ratio_q[0], ratio_q[-1]],
            "mean_difference_original_minus_sim_s": [diff_q[0], diff_q[-1]],
        }
    return result


def summarize(root, out):
    size, digest, rows = read_results(root)
    result = {"panel_size": size, "panel_sha256": digest,
              "engines": {e: describe(rows[e], size) for e in ENGINES},
              "paired": describe_pairs(rows)}
    result["all_recorded"] = all(len(rows[e]) == size for e in ENGINES)
    result["all_natural"] = result["paired"]["both_completed"] == size
    out.mkdir(parents=True, exist_ok=True)
    fields = ["index"] + [f"{e}_{key}" for e in ENGINES for key in FIELDS]
    with (out / "paired.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i in range(size):
            pair = {"index": i}
            for engine in ENGINES:
                row = rows[engine].get(i, {"outcome": "missing"})
                pair.update({f"{engine}_{key}": row.get(key) for key in FIELDS})
            writer.writerow(pair)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (out / "summary.json").write_text(report, encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing panel.txt and rows/*.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Destination for paired.csv and summary.json")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.out), allow_nan=False))
