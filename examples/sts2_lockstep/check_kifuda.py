"""Verify Kifuda's minimum selection and the following decision using saved original traces."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--panel-sha", required=True)
    p.add_argument("--diagnostic-build", required=True)
    p.add_argument("--control-host", type=Path, required=True)
    p.add_argument("--fixed-host", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True, help="JSON array of [character, panel_index, selector source]")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.control_host.read_bytes() != args.fixed_host.read_bytes():
        raise ValueError("Use the same probe binary with the control and fixed simulator cores")
    base = args.base.resolve(strict=True)
    snapshot = base / "diagnostics/builds" / args.diagnostic_build
    if hashlib.sha256((snapshot/"manifest.json").read_bytes()).hexdigest() != snapshot.name:
        raise ValueError("Wrong comparator deployment")
    sys.path.insert(0,str(snapshot/"examples/sts2_lockstep"))
    from compare import replay_one, verified_dispatch
    from run_panel import load_panel
    seeds = load_panel(base/"panel/formal.txt", args.panel_sha)
    formal = base/"formal"/args.panel_sha
    pairs = [(role,index) for role,index,source in json.loads(args.cases.read_bytes()) if source == "KIFUDA"]
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError("Expected distinct Kifuda regression cases")
    args.out.mkdir(parents=True, exist_ok=False)
    def one(pair):
        role,index = pair
        if index not in verified_dispatch(sorted((formal/"shards"/role).glob("*/result/dispatched.jsonl")), seeds, role):
            raise ValueError("Missing original dispatch")
        bundle = base/"diagnostics/results"/args.panel_sha/snapshot.name/role/f"{index:06}"
        trace = bundle/"projected.jsonl.gz"
        receipt = json.loads((bundle/"receipt.json").read_bytes())
        if hashlib.sha256(trace.read_bytes()).hexdigest() != receipt["trace_sha256"]:
            raise ValueError("Projected original trace disagrees with replay receipt")
        reports = []
        for label,host in (("control",args.control_host),("fixed",args.fixed_host)):
            report = args.out/f"{role}-{index}-{label}.json"
            replay_one(trace,seeds[index],index,role,base/"dotnet/dotnet",host,report)
            reports.append(json.loads(report.read_bytes()))
        old,new = reports
        gap = old["first_difference"]
        if (gap["status"],gap.get("original_only"),gap.get("simulator_only")) != (
                "candidate_difference", [], [[["confirm"], 1]]):
            raise ValueError(f"Control does not reproduce the empty confirm: {role} {index}")
        a,b = old["matched_original_steps"], new["matched_original_steps"]
        if a >= b:
            raise ValueError(f"Original selection failed to advance: {role} {index}")
        return role,index,a,b,new["first_difference"]["status"]
    with ThreadPoolExecutor(max_workers=3) as workers:
        for row in workers.map(one,pairs):
            print(*row,flush=True)
