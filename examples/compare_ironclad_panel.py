"""Compare Ironclad A10 policies on the same ordered panel of 1,000 seeds."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path

from compare_baselines import describe, index_results, paired_statistics, read_pair, read_panel


def validate_outcome(result, source):
    if not isinstance(result, str) or not result.strip() or result.strip() != result:
        raise ValueError(f"{source}: invalid outcome code")
    if result in {"started", "pending", "running"}:
        raise ValueError(f"{source}: attempt still in progress")


def read_outcomes(path, seeds):
    def rows(stream):
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (row["character"], row["ascension"]) != ("IRONCLAD", 10):
                raise ValueError(f"{path}:{number}: expected Ironclad A10")
            position = row["panel_index"]
            result = row["result"]
            if type(position) is not int:
                raise ValueError(f"{path}:{number}: expected a zero-based integer panel_index")
            validate_outcome(result, f"{path}:{number}")
            yield row["seed"], position, result

    with path.open(encoding="utf-8-sig") as stream:
        return index_results(rows(stream), seeds)


def summarize(policies):
    pairs = []
    for left, right in combinations(policies, 2):
        stats = paired_statistics(policies[left], policies[right])
        pairs.append({
            "left": left, "right": right,
            "both_win": stats["both_win"], "left_only": stats["alpha_only"],
            "right_only": stats["spire_only"], "neither_win": stats["neither_win"],
            "right_minus_left_percentage_points": stats["spire_minus_alpha_percentage_points"],
            "paired_normal_95_percentage_points": stats["paired_normal_95_percentage_points"],
            "mcnemar_exact_two_sided_p": stats["mcnemar_exact_two_sided_p"],
        })
    return {"policies": {name: describe(outcomes) for name, outcomes in policies.items()}, "pairs": pairs}


def summarize_panel(policies, ids, phase_starts):
    boundaries = [0, *phase_starts, len(ids)]
    if boundaries != sorted(set(boundaries)):
        raise ValueError("Phase starts must be unique, ascending indices inside the panel")
    report = summarize(policies)
    if phase_starts:
        report["phases"] = []
        for start, stop in zip(boundaries, boundaries[1:]):
            window = ids[start:stop]
            subset = {name: {key: outcomes[key] for key in window} for name, outcomes in policies.items()}
            report["phases"].append({"first_index": start, "last_index": stop - 1, **summarize(subset)})
    return report


def compare_public(path, phase_starts=()):
    data = path.read_bytes()
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig")))
    headers = reader.fieldnames or []
    if (len(headers) < 3 or headers[0] != "panel_index" or len(set(headers)) != len(headers)
            or not all(name.strip() for name in headers)):
        raise ValueError(f"{path}: expected panel_index followed by distinct policy names")
    policies = {name: {} for name in headers[1:]}
    for index, row in enumerate(reader):
        if row.get("panel_index") != str(index) or None in row:
            raise ValueError(f"{path}: malformed or misplaced row at index {index}")
        for name, outcomes in policies.items():
            result = row[name]
            validate_outcome(result, f"{path}:{reader.line_num}")
            outcomes[index] = result
    if len(policies[headers[1]]) != 1000:
        raise ValueError(f"{path}: expected 1,000 anonymous panel rows")
    return {"public_csv_sha256": sha256(data).hexdigest(), **summarize_panel(policies, range(1000), phase_starts)}


def compare(panel, baselines, previous=None, paired_csv=None, phase_starts=()):
    data = panel.read_bytes()
    seeds = read_panel(data)
    if len(seeds) != 1000:
        raise ValueError("Expected 1,000 seeds in the Ironclad A10 panel")
    policies = {}
    if previous:
        alpha, spire = read_pair(seeds, *previous, character="IRONCLAD")
        policies.update({"AlphaDefect (original host)": alpha, "SpireNet v2.1": spire})
    for name, path in baselines:
        if name in policies or name == "panel_index" or not name.strip():
            raise ValueError(f"Invalid or duplicate policy name: {name!r}")
        policies[name] = read_outcomes(Path(path), seeds)
    if len(policies) < 2:
        raise ValueError("Supply at least two policies to compare")

    report = {"seed_file_sha256": sha256(data).hexdigest(), **summarize_panel(policies, seeds, phase_starts)}
    if paired_csv is not None:
        with paired_csv.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["panel_index", *policies])
            for i, seed in enumerate(seeds):
                writer.writerow([i, *(outcomes[seed] for outcomes in policies.values())])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("panel", type=Path, nargs="?", help="Private seed text file in its original order")
    source.add_argument("--public-csv", type=Path, help="Recompute from the public anonymous table only")
    parser.add_argument("--baseline", nargs=2, action="append", default=[], metavar=("NAME", "JSONL"),
                        help="One final row per seed: panel_index, seed, character, ascension, result")
    parser.add_argument("--previous", nargs=2, type=Path, metavar=("ALPHA_SQLITE", "SPIRE_EPISODES"),
                        help="Include the original two v0.114.0 baselines")
    parser.add_argument("--paired-csv", type=Path, help="Create an anonymous table keyed by panel_index")
    parser.add_argument("--phase-start", action="append", type=int, default=[], metavar="INDEX",
                        help="Also compare all policies on each side of a documented implementation change")
    args = parser.parse_args()
    if args.public_csv:
        if args.baseline or args.previous or args.paired_csv:
            parser.error("--public-csv reads existing policy columns and cannot be combined with raw inputs or --paired-csv")
        result = compare_public(args.public_csv, args.phase_start)
    else:
        result = compare(args.panel, args.baseline, args.previous, args.paired_csv, args.phase_start)
    print(json.dumps(result, indent=2))
