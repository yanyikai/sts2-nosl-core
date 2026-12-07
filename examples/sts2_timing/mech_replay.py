"""Time only matching original transitions using the existing strict state and candidate comparator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from mech_dispatch import ROLES, cores


def choose_archived(base, work):
    build=(base/"diagnostics/concluding-build.txt").read_text().strip()
    panel=base/"panel/formal.txt"
    d=base/"diagnostics/results"/sha256(panel.read_bytes()).hexdigest()/build
    chosen=[]
    for role in ROLES:
        paths=sorted((d/role).glob("*/replay.json"))
        if len(paths)!=1000:
            raise ValueError(f"Incomplete 1000-game source for {role}")
        eligible=[]
        for p in paths:
            r=json.loads(p.read_bytes())
            if r["first_difference"]["status"]=="matched_terminal":
                eligible.append((r["matched_original_steps"],r["panel_index"]))
        eligible.sort()
        for k in range(4):
            length,index=eligible[len(eligible)*(2*k+1)//8]
            chosen.append(dict(role=role,index=index,original_steps=length,
                               eligible=len(eligible),quantile=(2*k+1)/8))
    with (work/"archive-selection.json").open("x") as f:
        json.dump(chosen,f)


def inputs(args):
    base,work,role,index=args.base,args.work,args.role,args.index
    build=(base/"diagnostics/concluding-build.txt").read_text().strip()
    if args.batch=="archive":
        panel=base/"panel/formal.txt"
        h=sha256(panel.read_bytes()).hexdigest()
        finite=base/"formal"/h
        proj=base/"diagnostics/results"/h/build/role/f"{index:06}"
        start=index//25*25
        ledger=finite/"shards"/role/f"{start:04}-{start+25:04}/result/dispatched.jsonl"
        from sts2_lockstep.compare import verified_dispatch
        seeds=panel.read_text().splitlines()
        if index not in verified_dispatch([ledger],seeds,role):
            raise ValueError("Archived original lacks its pre-dispatch identity")
        return seeds[index],proj/"projected.jsonl.gz",None,None
    folder=work/"original"/args.batch/f"{index:03}-{role}"
    seed=(work/(args.batch+".txt")).read_text().splitlines()[index]
    if (folder/"seed.txt").read_text().strip()!=seed:
        raise ValueError("New sample identity differs from pre-registration")
    ledger=[json.loads(x) for x in (folder/"out/dispatched.jsonl").read_text().splitlines()]
    if len(ledger)!=1 or ledger[0]["seed"]!=seed or ledger[0]["character"]!=role or ledger[0]["ascension"]!=10:
        raise ValueError("New original sample dispatch mismatch")
    clocks=json.loads((folder/"roundtrips.json").read_bytes())
    from sts2_lockstep.wire import ACTION,records
    wire=records(folder/"wire"/role/f"{index:06}.wire.gz")
    header=next(wire)
    if header["character"]!=role or header["panel_index"]!=index:
        raise ValueError("Wire header disagrees with timing episode")
    expected=[(s,row) for typ,s,row,_ in wire if typ==ACTION]
    if [(s,row) for s,row,_ in clocks]!=expected:
        raise ValueError("Every timed transition must have the original native action row")
    return seed,folder/"trace"/role/f"{index:06}.jsonl.gz",clocks,json.loads((folder/"original-profile.jsonl").read_bytes())


def timed(args):
    from sts2_lockstep import shadow
    from sts2_lockstep.original import read_trace
    seed,trace,clocks,profile=inputs(args)
    old_engine=shadow.Engine
    class TimedEngine(old_engine):
        def __init__(self,*a,**kw):
            self.wait_ns=0
            self.native_steps=0
            super().__init__(*a,**kw)
        def step(self,slot):
            tick=perf_counter_ns()
            frame=super().step(slot)
            self.wait_ns+=perf_counter_ns()-tick
            self.native_steps+=1
            return frame
    class TimedSession(shadow.ShadowSession):
        def _align(self,frame):
            view=super()._align(frame)
            if view is not None:
                ticks=self.raw.get("mech",{})
                self.observed.append((self.engine.wait_ns,self.engine.native_steps,
                                      ticks.get("advanceNs",0),ticks.get("direct",0),ticks.get("threadNs",0),
                                      ticks.get("processNs",0),ticks.get("crosses",0),ticks.get("crossNs",0)))
            return view
    shadow.Engine=TimedEngine
    out=(args.output_root or args.work/"sim-final")/args.batch/f"{args.index:06}-{args.role}"
    out.mkdir(parents=True, exist_ok=False)
    records=list(read_trace(trace))
    header=records[0]
    if header["panel_index"]!=args.index or header["character"]!=args.role:
        raise ValueError("Original trace identity mismatch")
    real_count=len(records)-2
    modes=("telemetry","production") if args.index%2 else ("production","telemetry")
    runs={}
    for mode in modes:
        host=(args.work/"probe-final/host" if mode=="telemetry" else args.work.parent/"combined/host")/"PolicyProbe.dll"
        rep=out/(mode+".json")
        tick=perf_counter_ns()
        with TimedSession(args.base/"dotnet/dotnet",host,seed,args.role,rep,panel_index=args.index) as s:
            start_ns=perf_counter_ns()-tick
            s.observed=[]
            for rec in records[1:]:
                frame=rec["frame"]
                if frame["type"]=="terminal":
                    s.finish(frame)
                    break
                if frame["type"]!="decision":
                    s.unsupported(frame.get("screen"),frame.get("reason",frame["type"]))
                    break
                if not s.before_action(frame,rec["chosen"]):
                    break
        result=json.loads(rep.read_bytes())
        observations=s.observed
        if not observations:
            measurements=[0]*8
        else:
            measurements=[last-first for first,last in zip(observations[0],observations[-1])]
        runs[mode]=(result,measurements,len(observations),start_ns)
    r,m,n,start=runs["production"]
    other,inside,n2,_=runs["telemetry"]
    for key in ("actions_sha256","matched_original_steps","first_difference"):
        if r[key]!=other[key]:
            raise ValueError("Instrumentation changed the comparison result")
    if n!=n2 or m[1]!=inside[1]:
        raise ValueError("Builds disagree on validated transitions")
    transitions=max(0,n-1)
    full=r["first_difference"]["status"]=="matched_terminal"
    if full and transitions!=real_count:
        raise ValueError("Wrong natural terminal denominator")
    row=dict(role=args.role,index=args.index,batch=args.batch,original_decisions=real_count,
             validated_transitions=transitions,matched_actions=r["matched_original_steps"],status=r["first_difference"]["status"],
             action_digest=r["actions_sha256"],sim_native_steps=m[1],sim_pipe_ns=m[0],sim_start_ns=start,
             sim_instrumented_pipe_ns=inside[0],sim_advance_ns=inside[2],sim_direct_prompts=inside[3],
             sim_thread_cpu_ns=inside[4],sim_process_cpu_ns=inside[5],sim_crosses=inside[6],sim_cross_process_cpu_ns=inside[7])
    if clocks is not None:
        if len(clocks)!=real_count:
            raise ValueError("Original round-trip count differs from the original journal")
        row.update(original_pipe_ns=sum(z[2] for z in clocks[:transitions]),
                   original_full_pipe_ns=sum(z[2] for z in clocks),original_phases=profile["phases"],
                   original_answer_to_boundary_cpu_ns=sum(a[2] for a in profile["kinds"].values()),
                   original_profile_frames=sum(a[0] for a in profile["kinds"].values()))
    (out/"metrics.json").write_text(json.dumps(row)+"\n")
    print(args.role,args.index,transitions,real_count,row["status"],flush=True)


def dispatch(a):
    if a.batch=="archive":
        rows=json.loads((a.work/"archive-selection.json").read_bytes())
    else:
        n=18 if a.batch=="panel" else 6
        rows=[dict(role=ROLES[i%6],index=i) for i in range(n)]
    selected_cores=cores()
    def lane(item):
        rank,role=item
        for row in rows:
            if row["role"]!=role:
                continue
            cmd=["taskset","-c",str(selected_cores[rank]),sys.executable,__file__,"one","--base",str(a.base),
                 "--work",str(a.work),"--batch",a.batch,"--role",role,"--index",str(row["index"])]
            if a.output_root:
                cmd.extend(["--output-root",str(a.output_root)])
            subprocess.run(cmd,check=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lane,enumerate(ROLES)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("select","run","one"))
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--role",choices=ROLES)
    p.add_argument("--index",type=int)
    p.add_argument("--batch",choices=("archive","warmup","panel"))
    p.add_argument("--output-root",type=Path,help="New directory for simulator-only repeats")
    a=p.parse_args()
    a.base,a.work=a.base.resolve(),a.work.resolve()
    if a.op=="select":
        choose_archived(a.base,a.work)
    elif a.op=="run":
        dispatch(a)
    else:
        timed(a)
