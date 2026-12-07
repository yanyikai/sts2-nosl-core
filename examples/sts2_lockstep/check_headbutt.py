"""Check Headbutt's sole public discard class on a stored original decision stream."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import grouped_select
from compare import replay_one, verified_dispatch
from run_panel import load_panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--panel-sha", required=True)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", default=[75, 150, 233])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    panel = load_panel(base / "panel/formal.txt", args.panel_sha)
    root = base / "formal" / args.panel_sha
    role = "IRONCLAD"
    indices = verified_dispatch(sorted((root / "shards" / role).glob("*/result/dispatched.jsonl")), panel, role)
    args.out.mkdir(parents=True, exist_ok=False)
    def singleton_only(original, view, raw):
        actions = view.frame.get("actions", [])
        return actions[0] if len(actions) == 1 else None
    for i in args.indices:
        if i not in indices:
            raise ValueError("Missing original dispatch")
        records = {}
        for name in ("control", "repaired"):
            report = args.out / f"{i:06d}.{name}.json"
            override = patch.object(grouped_select, "forced_choice", singleton_only)
            with override if name == "control" else nullcontext():
                replay_one(root/f"traces/{role}/{i:06d}.jsonl.gz", panel[i], i, role,
                           base/"dotnet/dotnet", args.host, report)
            records[name] = json.loads(report.read_bytes())
        before, after = records["control"], records["repaired"]
        finding = before["first_difference"]
        if (finding.get("status"), finding.get("original"), finding.get("simulator")) != ("screen_difference", "combat", "select"):
            raise AssertionError(f"Index {i} did not reach the expected control screen")
        if after["simulator_automatic_steps"].get("select/select", 0) <= before["simulator_automatic_steps"].get("select/select", 0):
            raise AssertionError(f"Index {i} did not consume the equivalent discard choice")
        if after["matched_original_steps"] <= before["matched_original_steps"]:
            raise AssertionError(f"Index {i} did not advance")
        print(i, before["matched_original_steps"], after["matched_original_steps"], after["first_difference"]["status"])
