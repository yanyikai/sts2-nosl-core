"""Audit three A10 policies by seed and character, or recompute from anonymous results."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
import re
from statistics import NormalDist

from compare_baselines import read_pair, read_panel
from compare_ironclad_panel import summarize
from compare_multiclass_baselines import ALL_CHARACTERS, CHARACTERS, read_loss_acts


ROOT = Path(__file__).resolve().parents[1]
PANEL_SHA = "31f1f3ffd315bedd9c0ca08090bd6bb997d755fd377216bba40a14ca9a0fc988"
COMMON_WEIGHTS = "7a120410a90221e0889a787ece486af4aff3b87907b2fb5b7eade9ad14779a29"
FOOL_WEIGHTS = "c8f3f816a0c31ad4536675a9621f5d8de79b28f1858f030865dabee58e70c0ec"
POLICIES = ("alphadefect", "spirenet", "instinct")
N_SEEDS = 1000
MISSING = {"user_stopped", "not_started"}


def fields(policies):
    return ["panel_index", "character", *policies, *(name + "_death_act" for name in policies)]


def valid_result(value):
    # Only publish short outcome codes, never raw errors, paths or seeds.
    return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,31}", value) and value not in {
        "started", "running", "pending", "unknown",
    }


def load_table(path, policies):
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields(policies):
            raise ValueError(f"Unexpected anonymous columns in {path}")
        for row in reader:
            index = int(row["panel_index"])
            role = row["character"]
            key = (index, role)
            if (not 0 <= index < N_SEEDS or str(index) != row["panel_index"] or role not in ALL_CHARACTERS
                    or key in table or None in row):
                raise ValueError(f"Invalid or duplicate anonymous index at {path}:{reader.line_num}")
            for policy in policies:
                status, act = row[policy], row[policy + "_death_act"]
                if (not valid_result(status) or (policy != "instinct" and status in MISSING)
                        or (act not in ("1", "2", "3") if status == "loss" else act != "")):
                    raise ValueError(f"Invalid outcome or death act for {key}, {policy}")
            table[key] = row
    if len(table) != len(ALL_CHARACTERS) * N_SEEDS:
        raise ValueError("The table must include all 6,000 distinct character/seed pairs")
    return table


def old_raw_paths(iron, multi, role):
    if role == "IRONCLAD":
        return (iron / "alpha/formal.sqlite",
                iron / "spire/formal-v2/paired-ironclad-a10/v41954-baseline.episodes.jsonl")
    name = role.lower()
    candidates = list((multi / "spire" / name / "formal" / f"paired-{name}-a10").glob("*.episodes.jsonl"))
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one completed SpireNet episode file for {role}")
    return multi / "alpha" / name / "formal.sqlite", candidates[0]


def audit_old_policy_rows(seeds, paths, role, table):
    results = read_pair(seeds, *paths, character=role)
    deaths = read_loss_acts(paths, *results)
    for i, seed in enumerate(seeds):
        row = table[i, role]
        for policy, outcomes, acts in zip(POLICIES[:2], results, deaths):
            if (row[policy], row[policy + "_death_act"]) != (outcomes[seed], str(acts.get(seed, ""))):
                raise ValueError(f"Published and private baselines differ at {role} index {i}, {policy}")


def audit_instinct_config(directory, role):
    cfg = json.loads((directory / "config.json").read_bytes())
    if (cfg["game_version"], cfg["panel_sha256"], cfg["weight_sha256"]) != (
            "v0.114.0", PANEL_SHA, COMMON_WEIGHTS):
        raise ValueError(f"Unexpected Instinct configuration for {role}")
    if role != "IRONCLAD" and (cfg.get("character"), cfg.get("ascension")) != (role, 10):
        raise ValueError(f"Wrong Instinct character or ascension for {role}")
    expected_fool = FOOL_WEIGHTS if role == "FOOL" else None
    if cfg.get("fool_weight_sha256") != expected_fool:
        raise ValueError(f"Unexpected Fool specialist configuration for {role}")


def audit_identity(row, role, i, seed):
    if (type(row["panel_index"]) is not int or
            (row["panel_index"], row["seed"], row["character"], row["ascension"]) != (i, seed, role, 10)):
        raise ValueError(f"Private start or settlement does not match index {i} for {role}")


def audit_instinct_row(row, role, i):
    status = row["result"]
    if not valid_result(status) or status in MISSING:
        raise ValueError(f"Invalid Instinct result for {role} index {i}")
    if status in ("win", "loss"):
        expected_driver = "victory" if status == "win" else "defeat"
        if row.get("driver_result") != expected_driver or row.get("fallbacks") != 0 or row.get("unsupported") != {}:
            raise ValueError(f"Conflicting terminal or a fallback in a settled {role} game at index {i}")
    if status == "loss" and (type(row.get("act")) is not int or row["act"] not in (1, 2, 3)):
        raise ValueError(f"Missing death act at {role} index {i}")
    return status, str(row["act"]) if status == "loss" else ""


def add_instinct(directory, role, seeds, table, stopped):
    audit_instinct_config(directory, role)
    expected_names = {f"{i:04d}.json" for i in range(len(seeds))}
    def files(subdir):
        path = directory / subdir
        if not path.is_dir():
            raise ValueError(f"Missing {role} directory {subdir}")
        return {p.name for p in path.glob("*.json")}
    starts, results = files("started"), files("episodes")
    if not results <= starts <= expected_names:
        raise ValueError(f"Unexpected index or settlement without a start for {role}")
    if not stopped and results != expected_names:
        raise ValueError(f"{role} is incomplete. Use --stopped only after all workers have stopped.")
    assembled = {}
    aggregate_path = directory / "episodes.jsonl"
    if aggregate_path.is_file():
        with aggregate_path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                row = json.loads(line)
                index = row["panel_index"]
                if type(index) is not int or index in assembled:
                    raise ValueError(f"Invalid aggregate index for {role}")
                assembled[index] = row
        if {f"{i:04d}.json" for i in assembled} != results:
            raise ValueError(f"Aggregate and individual records cover different {role} indices")
    elif not stopped:
        raise ValueError(f"Missing completed aggregate for {role}")
    for i, seed in enumerate(seeds):
        filename = f"{i:04d}.json"
        status, act = "not_started", ""
        if filename in starts:
            start = json.loads((directory / "started" / filename).read_bytes())
            audit_identity(start, role, i, seed)
            status = "user_stopped"
            if filename in results:
                row = json.loads((directory / "episodes" / filename).read_bytes())
                audit_identity(row, role, i, seed)
                if any(row.get(k) != v for k, v in start.items()) or (assembled and assembled[i] != row):
                    raise ValueError(f"Conflicting private records at {role} index {i}")
                status, act = audit_instinct_row(row, role, i)
        table[i, role].update(instinct=status, instinct_death_act=act)


def check_previous_iron(path, table):
    columns = {"alphadefect": "AlphaDefect (original host)", "spirenet": "SpireNet v2.1", "instinct": "Instinct"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in zip(range(N_SEEDS), csv.DictReader(stream), strict=True):
            if row["panel_index"] != str(i) or any(table[i, "IRONCLAD"][p] != row[column] for p, column in columns.items()):
                raise ValueError(f"The published Ironclad three-policy outcomes differ at index {i}")


def audit_private(args):
    data = args.seeds.read_bytes()
    seeds = read_panel(data)
    if len(seeds) != N_SEEDS or sha256(data).hexdigest() != PANEL_SHA:
        raise ValueError("Expected the original ordered 1,000-seed panel")
    table = load_table(args.previous, POLICIES[:2])
    for role in ALL_CHARACTERS:
        audit_old_policy_rows(seeds, old_raw_paths(args.iron, args.multi, role), role, table)
        directory = args.instinct / ("formal" if role == "IRONCLAD" else "characters/formal/" + role.title())
        add_instinct(directory, role, seeds, table, args.stopped)
    check_previous_iron(args.previous_iron, table)
    return table


def coverage(table, keys):
    counts = Counter(table[key]["instinct"] for key in keys)
    planned = sum(counts.values())
    completed = planned - counts["user_stopped"] - counts["not_started"]
    return {"planned": planned, "started": planned-counts["not_started"], "with_result": completed,
            "terminal_win_or_loss": counts["win"]+counts["loss"], "wins": counts["win"], "losses": counts["loss"],
            "technical_interruptions": completed-counts["win"]-counts["loss"], "user_stopped": counts["user_stopped"],
            "not_started": counts["not_started"]}


def pooled(table, roles):
    keys = [(i, r) for i in range(N_SEEDS) for r in roles]
    covered = coverage(table, keys)
    keys = [key for key in keys if table[key]["instinct"] not in MISSING]
    by_seed = {}
    for i, role in keys:
        by_seed.setdefault(i, []).append(table[i, role])
    n = len(keys)
    stats = {}
    for policy in POLICIES:
        counts = Counter(table[key][policy] for key in keys)
        stats[policy] = {"n": n, "wins": counts["win"], "win_rate": counts["win"]/n if n else None,
                         "outcomes": dict(sorted(counts.items()))}
    pairs = []
    for left, right in combinations(POLICIES, 2):
        outcomes = Counter((table[k][left] == "win", table[k][right] == "win") for k in keys)
        left_only, right_only = outcomes[True, False], outcomes[False, True]
        point = (right_only - left_only) / n if n else None
        interval = None
        if len(by_seed) > 1:
            # Cluster-robust linearized variance of the pooled ratio, one cluster per seed.
            residuals = [sum((row[right] == "win") - (row[left] == "win") for row in rows) - point*len(rows)
                         for rows in by_seed.values()]
            m = len(residuals)
            radius = NormalDist().inv_cdf(0.975) * sqrt(m/(m-1)*sum(x*x for x in residuals)) / n
            interval = [100*max(-1.0, point-radius), 100*min(1.0, point+radius)]
        pairs.append({"left": left, "right": right, "both_win": outcomes[True, True], "left_only": left_only,
                      "right_only": right_only, "neither_win": outcomes[False, False],
                      "right_minus_left_pp": 100*point if n else None, "seed_clustered_normal_95_pp": interval})
    return {"weighting": "One vote per role/index with an Instinct result; role sample sizes may differ.",
            "coverage": covered, "distinct_seed_indices": len(by_seed), "policies": stats, "pairs": pairs}


def summarize_table(table):
    report = {}
    for role in ALL_CHARACTERS:
        indices = [i for i in range(N_SEEDS) if table[i, role]["instinct"] not in MISSING]
        results = {p: {i: table[i, role][p] for i in indices} for p in POLICIES}
        item = summarize(results) if indices else {"policies": {}, "pairs": []}
        item["coverage"] = coverage(table, [(i, role) for i in range(N_SEEDS)])
        for policy, stats in item["policies"].items():
            outcomes = stats["outcomes"]
            settled = outcomes.get("win", 0) + outcomes.get("loss", 0)
            acts = Counter(table[i, role][policy + "_death_act"] for i in indices if results[policy][i] == "loss")
            stats.update(n=len(indices), settled=settled, technical_interruptions=len(indices)-settled,
                         deaths_by_act=dict(sorted(acts.items())))
        report[role] = item
    return {
        "denominator": "Per role all three policies use exactly the indices having a persisted Instinct result. "
                       "Technical outcomes remain in that denominator. user_stopped and not_started are excluded for all three. "
                       "Pooled counts weight each available role/index equally; role sample sizes differ.",
        "ironclad_alphadefect": "Original host could expose unrevealed innate-card order. Per-game effect unknown.",
        "per_character": report, "six_roles": pooled(table, ALL_CHARACTERS),
        "five_roles_with_corrected_alphadefect_host": pooled(table, CHARACTERS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-csv", type=Path, help="Recompute anonymously from the three-policy table")
    parser.add_argument("--paired-csv", type=Path, help="Create a new anonymous table after all private checks pass")
    parser.add_argument("--summary-json", type=Path, help="Write the same report to a new JSON file")
    parser.add_argument("--stopped", action="store_true", help="Audit incomplete private records after the batch has stopped")
    parser.add_argument("--seeds", type=Path, default=ROOT/"runs/baseline-20261203/seeds.txt")
    parser.add_argument("--previous", type=Path, default=ROOT/"docs/multiclass-baseline-pairs.csv")
    parser.add_argument("--previous-iron", type=Path, default=ROOT/"docs/ironclad-four-policy-pairs.csv")
    parser.add_argument("--iron", type=Path, default=ROOT/"runs/baseline-20261203")
    parser.add_argument("--multi", type=Path, default=ROOT/"runs/multiclass-20261203")
    parser.add_argument("--instinct", type=Path, default=ROOT/"runs/instinct-20261203")
    args = parser.parse_args()
    if args.public_csv and args.paired_csv:
        parser.error("Use --paired-csv with the private audit")
    table = load_table(args.public_csv, POLICIES) if args.public_csv else audit_private(args)
    stats = summarize_table(table)
    if args.paired_csv:
        with args.paired_csv.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields(POLICIES), lineterminator="\n")
            writer.writeheader()
            for i in range(N_SEEDS):
                writer.writerows(table[i, role] for role in ALL_CHARACTERS)
    payload = json.dumps(stats, indent=2) + "\n"
    if args.summary_json:
        with args.summary_json.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
