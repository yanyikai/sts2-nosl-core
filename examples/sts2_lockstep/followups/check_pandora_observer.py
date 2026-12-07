"""Compare an explicit historical observer profile to already frozen SpireNet traces."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
from sts2_lockstep.compare import replay_one, verified_dispatch
from sts2_lockstep.original import read_trace
from sts2_lockstep.protocol import key
from sts2_lockstep.run_panel import ROLES, load_panel


def groups(root):
    targets, controls={},{}
    for p in sorted(root.glob("*/*/replay.json")):
        r=json.loads(p.read_bytes())
        role=r["character"]
        d=r["first_difference"]
        if str((d.get("first_field") or {}).get("path","")).startswith("public.deck"):
            previous=None
            for row in read_trace(p.with_name("projected.jsonl.gz")):
                if row.get("seq")==r["matched_original_steps"]:
                    if (previous and previous.get("chosen")==["event_relic","PANDORAS_BOX"] and
                        previous["frame"]["public"].get("event")=="DARV"):
                        targets.setdefault(role,[]).append((p,r,False))
                    break
                previous=row
        elif d["status"]=="matched_terminal" and role not in controls:
            # A comparable non-Pandora choice at this Ancient must remain unchanged.
            relics=[x["chosen"][1] for x in read_trace(p.with_name("projected.jsonl.gz"))
                    if x.get("type")=="step" and x["frame"].get("public",{}).get("event")=="DARV"
                    and x.get("chosen",[])[:1]==["event_relic"]]
            if relics and "PANDORAS_BOX" not in relics:controls[role]=(p,r,True)
    if set(controls)!=set(ROLES): raise ValueError("Missing non-Pandora controls")
    return targets,controls


def verify(job,args,seeds):
    path,old,control=job
    role,ix=old["character"],old["panel_index"]
    trace=path.with_name("projected.jsonl.gz")
    with trace.open("rb") as stream: signature=file_digest(stream,"sha256").hexdigest()
    if old["original_trace_sha256"]!=signature or json.loads(path.with_name("receipt.json").read_bytes())["trace_sha256"]!=signature:
        raise ValueError("Original trace checksum changed")
    dst=args.output/args.mode/role/f"{ix:06d}.json"
    if not dst.exists(): replay_one(trace,seeds[ix],ix,role,args.dotnet,args.host,dst,reference_sha256=signature)
    new=json.loads(dst.read_bytes())
    ob,nb=old["simulator_assemblies_sha256"],new["simulator_assemblies_sha256"]
    if ob["PolicyProbe.dll"]!=nb["PolicyProbe.dll"] or ob==nb or nb["Sts2Sim.Core.dll"]!=args.core_sha or new["original_trace_sha256"]!=signature:
        raise ValueError("Different probe, wrong reference, or wrong comparison core")
    a,b=old["matched_original_steps"],new["matched_original_steps"]
    if b<a or ((control or args.mode=="native") and (a!=b or old["first_difference"]!=new["first_difference"])):
        raise ValueError("A previously matched prefix regressed or native reference changed")
    actions=sha256(); rows=iter(read_trace(trace)); next(rows)
    for step in range(b+1):
        if step==a and actions.hexdigest()!=old["actions_sha256"]: raise ValueError("Wrong old action prefix")
        if step==b:
            if actions.hexdigest()!=new["actions_sha256"]: raise ValueError("Wrong new action prefix")
            break
        actions.update((key(next(rows)["chosen"])+"\n").encode())
    return control,role,b-a,new["first_difference"]["status"]


def main(args):
    if args.mode=="historical": os.environ["STS2_COMPARE_LEGACY_PANDORA_OBSERVER"]="1"
    else: os.environ.pop("STS2_COMPARE_LEGACY_PANDORA_OBSERVER",None)
    seeds=load_panel(args.panel,args.panel_sha)
    targets,controls=groups(args.results)
    jobs=[]
    for role in ROLES:
        subset=targets.get(role,[])[:args.per_role]
        subset=[*subset,controls[role]]
        registered=verified_dispatch((args.shards/role).glob("*/result/dispatched.jsonl"),seeds,role)
        if {r["panel_index"] for _,r,_ in subset}-registered:raise ValueError("Unverified original dispatch")
        jobs.extend(subset)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(lambda x:verify(x,args,seeds),jobs))
    tested=[r for r in rows if not r[0]]
    print(json.dumps({"mode":args.mode,"affected":len(tested),"controls":len(rows)-len(tested),
                      "crossed":sum(n>0 for c,r,n,s in tested),"gained_steps":sum(n for c,r,n,s in tested),
                      "crossed_to_terminal":sum(n>0 and s=="matched_terminal" for c,r,n,s in tested),
                      "roles":dict(Counter(r for c,r,n,s in tested if n>0))},sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("results","panel","shards","host","dotnet","output"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--mode",choices=("native","historical"),required=True)
    p.add_argument("--core-sha",required=True)
    p.add_argument("--panel-sha",required=True)
    p.add_argument("--per-role",type=int)
    p.add_argument("--workers",type=int,default=2)
    main(p.parse_args())
