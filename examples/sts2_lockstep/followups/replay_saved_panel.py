"""Compare a frozen build on previously projected, verified original actions without rerunning the original."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_case(job):
    role, index, seed, old_bundle, output, base, meta, inspect_guards = job
    from compare import replay_one

    old_trace = old_bundle/"projected.jsonl.gz"
    receipt = json.loads((old_bundle/"receipt.json").read_bytes())
    old_report = old_bundle/"replay.json"
    old = json.loads(old_report.read_bytes())
    if (receipt["character"],receipt["panel_index"],receipt["panel_sha256"],receipt["build_sha256"],
        receipt["report_sha256"],receipt["trace_sha256"]) != (
        role,index,meta["panel"],meta["control"],digest(old_report),digest(old_trace)):
        raise ValueError(f"Wrong input receipt for {role}/{index}")
    if old["original_trace_sha256"] != receipt["trace_sha256"]:
        raise ValueError("Reference replay uses a different original observation")
    target = output/role/f"{index:06}.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    host = base/"diagnostics/builds"/meta["build"]/"probe/PolicyProbe.dll"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            report = Path(scratch)/"replay.json"
            replay_one(old_trace,seed,index,role,base/"dotnet/dotnet",host,report,reference_sha256=receipt["trace_sha256"])
            try:
                os.link(report,target)
            except FileExistsError:
                if report.read_bytes() != target.read_bytes():
                    raise ValueError(f"Concurrent replays disagree for {role}/{index}")
    new = json.loads(target.read_bytes())
    if (new["character"],new["panel_index"],new["original_trace_sha256"],new["simulator_assemblies_sha256"]) != (
         role,index,receipt["trace_sha256"],meta["assemblies"]):
        raise ValueError("New replay disagrees with the selected original or core")
    finding = new["first_difference"]
    if finding["status"] == "matched_terminal" and new["matched_original_steps"] != receipt["original_decisions"]:
        raise ValueError("Terminal reached without every original action")
    old_steps, new_steps = old["matched_original_steps"],new["matched_original_steps"]
    before, after = old["first_difference"]["status"],finding["status"]
    detail = ""
    if inspect_guards and new_steps > old_steps:
        with gzip.open(old_trace,"rt") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("type") == "step" and row["seq"] == old_steps:
                    detail = row["chosen"][0]
                    break
    return (role,index,old_steps,new_steps,before,after,detail,old["actions_sha256"]==new["actions_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",required=True,type=Path)
    p.add_argument("--panel",required=True)
    p.add_argument("--control",required=True)
    p.add_argument("--build",required=True)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--cohort",choices=("all","regent-select"),default="all")
    p.add_argument("--controls",type=int,default=0)
    p.add_argument("--begin",type=int,default=0)
    p.add_argument("--end",type=int,default=1000)
    p.add_argument("--workers",type=int,default=8)
    args = p.parse_args()
    if sys.platform != "linux" or not 0 <= args.begin < args.end <= 1000 or args.workers < 1:
        p.error("Use Inspire Linux with a valid range and worker count")
    os.umask(0o077)
    base = args.base.resolve(strict=True)
    builds = base/"diagnostics/builds"
    sys.path.insert(0,str(builds/args.build/"examples/sts2_lockstep"))
    from diagnose_panel import check_build
    from compare import verified_dispatch
    from run_panel import load_panel, ROLES
    assemblies = check_build(builds/args.build,base)
    check_build(builds/args.control,base)
    def original_dependencies(key):
        files = json.loads((builds/key/"manifest.json").read_bytes())["files"]
        return {p:v for p,v in files.items() if p.startswith("reader/") or
                Path(p).name in {"reproject.py","wire.py","original.py","original_frame.py"}}
    if original_dependencies(args.control) != original_dependencies(args.build):
        raise ValueError("Original projection changed: regenerate projections from the original wires")
    seeds = load_panel(base/"panel/formal.txt",args.panel)
    root = base/"formal"/args.panel
    previous = base/"diagnostics/results"/args.panel/args.control
    meta = {"panel":args.panel,"build":args.build,"control":args.control,"assemblies":assemblies}
    output = args.output.resolve()/args.build
    output.mkdir(exist_ok=True,parents=True)
    jobs = []
    for role in (ROLES if args.cohort=="all" else ["REGENT"]):
        registered = verified_dispatch(sorted((root/"shards"/role).glob("*/result/dispatched.jsonl")),seeds,role)
        controls = 0
        for i in range(args.begin,args.end):
            old_bundle = previous/role/f"{i:06}"
            old = json.loads((old_bundle/"replay.json").read_bytes())["first_difference"]
            target = (old.get("original"),old.get("simulator")) == ("select","combat")
            if args.cohort=="regent-select" and not target:
                if controls>=args.controls or old["status"]!="matched_terminal":
                    continue
                controls+=1
            if i not in registered:
                raise ValueError("Original episode was never registered")
            jobs.append((role,i,seeds[i],old_bundle,output,base,meta,args.cohort=="regent-select" and target))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(verify_case,jobs,chunksize=1))
    stats = Counter()
    groups = Counter()
    for _,_,old_steps,new_steps,before,after,detail,same_actions in rows:
        stats["total"]+=1
        stats["lengthened"]+=new_steps>old_steps
        stats["shortened"]+=new_steps<old_steps
        stats["new_terminal"]+=before!="matched_terminal" and after=="matched_terminal"
        stats["lost_terminal"]+=before=="matched_terminal" and after!="matched_terminal"
        stats["terminal"]+=after=="matched_terminal"
        stats["same_actions_and_terminal"]+=before==after=="matched_terminal" and same_actions
        stats["new_steps"]+=new_steps
        stats["old_steps"]+=old_steps
        if detail:
            groups[detail]+=1
    print(json.dumps(dict(meta=meta,summary=stats,first_passed_actions=groups),sort_keys=True))
