"""Audit every original-combat / simulator-select first difference and six non-equivalent controls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
from sts2_lockstep.compare import replay_one, verified_dispatch
from sts2_lockstep.original import read_trace
from sts2_lockstep.protocol import key
from sts2_lockstep.run_panel import ROLES, load_panel


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def choose(originals):
    targets, controls = [], {}
    for path in sorted(originals.glob("*/*/replay.json")):
        old = json.loads(path.read_bytes())
        difference = old["first_difference"]
        role = old["character"]
        if (difference.get("original"), difference.get("simulator")) == ("combat", "select"):
            targets.append((path, old, False))
        elif role not in controls and difference["status"] == "matched_terminal":
            # Select actual games with at least one non-interchangeable pile choice.
            for row in read_trace(path.with_name("projected.jsonl.gz")):
                frame = row.get("frame", {})
                if frame.get("screen") == "select" and len({a[1] for a in frame["actions"] if a[0]=="select_group"}) >= 2:
                    controls[role] = (path, old, True)
                    break
    if set(controls) != set(ROLES):
        raise ValueError("No distinct-choice terminal control for a role")
    return targets, list(controls.values())


def verify(args, seeds, job):
    path, old, control = job
    role, index = old["character"], old["panel_index"]
    trace = path.with_name("projected.jsonl.gz")
    receipt = json.loads(path.with_name("receipt.json").read_bytes())
    signature = checksum(trace)
    if signature != old["original_trace_sha256"] or signature != receipt["trace_sha256"]:
        raise ValueError("Original receipt differs")
    dest = args.output / role / f"{index:06d}.json"
    if not dest.exists():
        replay_one(trace, seeds[index], index, role, args.dotnet, args.host, dest, reference_sha256=signature)
    new = json.loads(dest.read_bytes())
    o,n = old["simulator_assemblies_sha256"],new["simulator_assemblies_sha256"]
    if (o == n or o["Sts2Sim.Core.dll"] != n["Sts2Sim.Core.dll"] or n["PolicyProbe.dll"] != args.probe_sha or
            new["original_trace_sha256"] != signature or (role, index) != (new["character"], new["panel_index"])):
        raise ValueError("Inputs and builds do not match the specified bridge-only A/B")
    old_n, new_n = old["matched_original_steps"], new["matched_original_steps"]
    if new_n < old_n or (control and (old_n != new_n or old["first_difference"] != new["first_difference"])):
        raise ValueError("A previous strict prefix regressed or its control changed")
    digest = sha256()
    records = iter(read_trace(trace))
    next(records)
    for seq in range(new_n + 1):
        if seq == old_n and digest.hexdigest() != old["actions_sha256"]:
            raise ValueError("Old action prefix changed")
        if seq == new_n:
            if digest.hexdigest() != new["actions_sha256"]:
                raise ValueError("Extended action prefix differs from the original")
            break
        row = next(records)
        if seq==old_n and (row["frame"]["screen"]!="combat" or row["frame"].get("auto_steps",0)<1):
            raise ValueError("A changed decision requires a real original automatic step before its combat frame")
        digest.update((key(row["chosen"]) + "\n").encode())
    return control, new_n - old_n, new["first_difference"]["status"]


def main(args):
    seeds = load_panel(args.panel, args.panel_sha)
    targets, controls = choose(args.results)
    if args.per_role:
        limited = []
        for role in ROLES:
            limited.extend([job for job in targets if job[1]["character"]==role][:args.per_role])
        targets = limited
    jobs = [*targets, *controls]
    for role in ROLES:
        registered = verified_dispatch((args.shards/role).glob("*/result/dispatched.jsonl"), seeds, role)
        if {r["panel_index"] for _,r,_ in jobs if r["character"]==role} - registered:
            raise ValueError("Original dispatch missing")
    actual = checksum(args.host)
    if actual != args.probe_sha:
        raise ValueError("Unexpected follow-up probe checksum")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(lambda job:verify(args,seeds,job),jobs))
    gains=[(steps,why) for control,steps,why in rows if not control and steps]
    result={"targeted":len(targets),"distinct_choice_controls":len(controls),"crossed":len(gains),
            "same_first_step":len(targets)-len(gains),"additional_matched_decisions":sum(n for n,_ in gains),
            "terminal_after_crossing":sum(why=="matched_terminal" for _,why in gains),
            "next_first_differences":dict(Counter(why for _,why in gains))}
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("results","panel","shards","dotnet","host","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--panel-sha",required=True)
    parser.add_argument("--probe-sha",required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--per-role",type=int,help="Use only the first N affected indices per role")
    main(parser.parse_args())
