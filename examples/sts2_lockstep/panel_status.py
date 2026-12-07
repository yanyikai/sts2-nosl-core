"""Summarize original-game outcomes and shadow coverage without exposing seeds."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from run_panel import ROLES, load_panel


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.endswith("\n") and line.strip():
                yield json.loads(line)


def load_episodes(root, panel, role):
    assigned, episodes = {}, {}
    for result in sorted((root / "shards" / role).glob("*/result")):
        ledger = result / "dispatched.jsonl"
        if not ledger.exists():
            continue
        for row in rows(ledger):
            i = row["panel_index"]
            if (not 0 <= i < len(panel) or row["seed"] != panel[i] or row["character"] != role
                    or row["ascension"] != 10 or i in assigned):
                raise ValueError(f"Dispatch or uniqueness check failed for {role} {i}")
            assigned[i] = row["seed"]
        for path in result.rglob("*episodes.jsonl"):
            for row in rows(path):
                # v2.1 writes a shard-local seed_id; the Fool runner stores a global index.
                i = row["panel_index"] if "panel_index" in row else int(result.parent.name.split("-")[0]) + int(row["seed_id"])
                if (i in episodes or row["seed"] != assigned[i]
                        or row.get("lineup", row.get("character")) != role or row["ascension"] != 10):
                    raise ValueError(f"Episode disagreed with dispatch for {role} {i}")
                episodes[i] = row["result"]
    return assigned, episodes


def summarize(root, panel, role):
    assigned, episodes = load_episodes(root, panel, role)
    differences, fields = Counter(), Counter()
    matched = []
    directory = root / "traces" / role
    for path in directory.glob("*.shadow.json"):
        report = json.loads(path.read_bytes())
        index = report["panel_index"]
        if index not in assigned or report["character"] != role or report["mode"] != "live":
            raise ValueError(f"Unpaired live shadow report for {role} {index}")
        first = report["first_difference"]
        differences[first["status"]] += 1
        if field := first.get("first_field"):
            fields[field.get("field", field.get("path","unknown"))] += 1
        matched.append(report["matched_original_steps"])
    return dict(dispatched=len(assigned), outcomes=dict(Counter(episodes.values())),
                terminal_or_interrupted_traces=sum(1 for _ in directory.glob("*.jsonl.gz")),
                shadow_status=dict(differences), compared_decisions=sum(matched),
                first_public_fields=dict(fields))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--panel-sha", required=True)
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    panel = load_panel(args.base / "panel/formal.txt", args.panel_sha)
    root = args.base / "formal" / args.panel_sha
    results = {role:summarize(root,panel,role) for role in ROLES}
    print(json.dumps({"panel_sha256":args.panel_sha,"roles":results},indent=2))
    if args.require_complete and any(
        v["dispatched"] != 1000 or sum(v["outcomes"].values()) != 1000 or
        v["terminal_or_interrupted_traces"] != 1000 or sum(v["shadow_status"].values()) != 1000
        for v in results.values()
    ):
        sys.exit("Formal panel is incomplete")
