"""Read the anonymous 6,000-pair export and reproduce the published win and agreement counts."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def summary(rows):
    outcomes = Counter(r["result"] for r in rows)
    result = {"n": len(rows), "outcomes": outcomes, "original_decisions": sum(int(r["original_decisions"]) for r in rows)}
    for source in ("live", "replay"):
        steps = [int(r[source+"_matched_decisions"]) for r in rows]
        statuses = Counter(r[source+"_status"] for r in rows)
        result[source] = {"status": dict(statuses), "matched_decisions": sum(steps), "median_prefix": median(steps)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    grouped = defaultdict(list)
    for row in all_rows:
        grouped[row["character"]].append(row)
    roles = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
    if set(grouped) != set(roles):
        raise ValueError("Expected six roles")
    for role in roles:
        if sorted(int(r["panel_index"]) for r in grouped[role]) != list(range(1000)):
            raise ValueError(f"Missing or duplicate panel index for {role}")
    totals = summary(all_rows)
    for source in ("live", "replay"):
        totals[source]["first_difference_categories"] = dict(Counter(
            row[source+"_category"] for row in all_rows).most_common())
    print(json.dumps({"all": totals, "by_role": {r:summary(grouped[r]) for r in roles}}, indent=2))
