"""Replay formal pile-selection cases on the same simulator core before and after splitting printed costs."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

from diagnose_panel import check_build, diagnose
from compare import verified_dispatch
from run_panel import load_panel


def check(job):
    base, snapshot, panel_sha, role, index, seed, assemblies, old_steps = job
    _, status, steps, *_ = diagnose((base, snapshot, panel_sha, role, index, seed, assemblies))
    return role, status, steps - old_steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--panel-sha", required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--test-build", required=True)
    parser.add_argument("--per-role", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    panel = load_panel(base/"panel/formal.txt", args.panel_sha)
    builds = base/"diagnostics/builds"
    test = builds/args.test_build
    assemblies = check_build(test, base)
    if check_build(builds/args.control, base) != assemblies:
        sys.exit("The control and test must use identical engine assemblies")
    folder = base/"diagnostics/results"/args.panel_sha/args.control
    cases = defaultdict(list)
    for path in sorted(folder.glob("*/*/replay.json")):
        data = json.loads(path.read_bytes())
        role = data["character"]
        if len(cases[role]) >= args.per_role:
            continue
        finding = data["first_difference"]
        if finding["status"] == "bridge_coverage" and "variants share" in finding.get("reason", ""):
            cases[role].append((data["panel_index"], data["matched_original_steps"]))
    out = Counter()
    for role, group in cases.items():
        if not group:
            continue
        registered = verified_dispatch(sorted((base/"formal"/args.panel_sha/"shards"/role).glob("*/result/dispatched.jsonl")),panel,role)
        if any(i not in registered for i,_ in group):
            raise ValueError("A comparison case lacks an original dispatch")
        jobs = [(base,test,args.panel_sha,role,i,panel[i],assemblies,steps) for i,steps in group]
        # The five standard readers and the newer Fool reader have distinct schemas.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for _, status, advance in pool.map(check,jobs):
                out["pairs"] += 1
                out["crossed_previous_difference"] += int(advance > 0)
                out["lost_prefix"] += int(advance < 0)
                out["matched_terminal"] += int(status == "matched_terminal")
                out["additional_matched_decisions"] += advance
    print(json.dumps(out, sort_keys=True))
