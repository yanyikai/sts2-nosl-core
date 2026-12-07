"""Audit the fresh triplet ledger and export anonymous paired timings and opening comparisons."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sts2_timing.compare_inputs import compare_openings,public_openings,simulator_prefix
from sts2_timing.run import load_panel,sha

ENGINES=("original","legacy","corrected")
TIMES=("seconds","first_decision_s","engine_step_s","policy_s","forward_s","projection_s","capture_s","host_cpu_s","process_cpu_s")


def distribution(values):
    x=np.asarray(values,dtype=float)
    return dict(min=float(x.min()),q25=float(np.percentile(x,25)),median=float(np.median(x)),
                mean=float(x.mean()),q75=float(np.percentile(x,75)),max=float(x.max()))


def metrics(rows):
    natural=[v for v in rows if v["outcome"] in ("win","loss")]
    total_steps=sum(r["steps"] for r in natural)
    output=dict(n=len(rows),outcomes=dict(Counter(r["outcome"] for r in rows)),total_steps=total_steps)
    if not natural:return output
    steps_by_screen=Counter()
    for r in natural:steps_by_screen.update(r["steps_by_screen"])
    sums={k:sum(r[k] for r in natural) for k in TIMES}
    output.update(seconds=distribution([r["seconds"] for r in natural]),
                  steps=distribution([r["steps"] for r in natural]),floor=distribution([r["floor"] for r in natural]),
                  floors=dict(sorted(Counter(r["floor"] for r in natural).items())),steps_by_screen=dict(steps_by_screen),
                  mean_s={k:v/len(natural) for k,v in sums.items()},
                  post_start_ms_per_step=1000*(sums["seconds"]-sums["first_decision_s"])/total_steps,
                  ms_per_step={k:1000*sums[k]/total_steps for k in ("engine_step_s","policy_s","forward_s","projection_s","capture_s")})
    return output


def compare_times(pairs,left,right):
    rows=[(p[left],p[right]) for p in pairs if p[left]["outcome"] in ("win","loss") and p[right]["outcome"] in ("win","loss")]
    if not rows:return {"n":0}
    ix=np.random.default_rng(20261203).integers(0,len(rows),size=(10000,len(rows)))
    values={}
    for name in ("seconds","post_start_s","post_start_ms_per_step"):
        times=[];denom=[]
        for a,b in rows:
            times.append([r["seconds"] if name=="seconds" else r["seconds"]-r["first_decision_s"] for r in (a,b)])
            denom.append([r["steps"] if name.endswith("per_step") else 1 for r in (a,b)])
        times,denom=np.asarray(times),np.asarray(denom)
        avg=times.sum(axis=0)/denom.sum(axis=0)
        draws=times[ix].sum(axis=1)/denom[ix].sum(axis=1)
        values[name]=dict(ratio_left_over_right=float(avg[0]/avg[1]),
                          bootstrap95=np.percentile(draws[:,0]/draws[:,1],[2.5,97.5]).tolist())
    return dict(n=len(rows),**values)


def summary(base,root,out):
    cfg=json.loads((root/"triplet-config.json").read_bytes())
    panel=load_panel(root,"panel",cfg["panel_sha256"]);warm=load_panel(root,"warmup",cfg["warmup_sha256"])
    quit_info=json.loads((root/"exit.json").read_bytes())
    if not quit_info["inputs_unchanged"] or not all(sha(base/file)==value for file,value in cfg["inputs"].items()):
        raise ValueError("A frozen binary or weight changed")
    sys.path.insert(0,str(base/"original/spirenet-2.1/py"))
    from spire.vocab import Vocab
    vocab=Vocab.load(base/"original/spirenet-2.1/host/vocab/vocab.json")
    expected={(stage,i,e) for stage,data in (("formal",panel),("warmup",warm)) for i in range(len(data)) for e in ENGINES}
    for folder,ext in (("starts",""),("episodes",".json")):
        names={f.name for f in (root/folder).iterdir()}
        if names!={f"{stage}-{i:03}-{e}"+ext for stage,i,e in expected}:raise ValueError("Incomplete or extra "+folder)
    results={}; warm_rows=[]
    for stage,i,e in sorted(expected):
        name=f"{stage}-{i:03}-{e}"
        claim=json.loads((root/"starts"/name).read_bytes()); row=json.loads((root/"episodes"/(name+".json")).read_bytes())
        if (claim["stage"],claim["index"],claim["engine"],claim["seed"])!=(stage,i,e,(panel if stage=="formal" else warm)[i]):
            raise ValueError("Dispatch differs from the frozen inputs")
        if (row["stage"],row["index"],row["engine"],row["cpu"])!=(stage,i,e,claim["cpu"]):
            raise ValueError("Timing row differs from the registered dispatch")
        if row["outcome"] in ("win","loss") and (sum(row["steps_by_screen"].values())!=row["steps"] or
                not 0<row["forward_s"]<=row["policy_s"]<=row["seconds"] or not 0<=row["first_decision_s"]<row["seconds"]):
            raise ValueError("Inconsistent step or timing account")
        if stage=="formal":results[i,e]=row
        else:warm_rows.append(row)
    if any(v["outcome"] not in ("win","loss") for v in warm_rows):raise ValueError("Failed preflight")
    pairs=[{e:results[i,e] for e in ENGINES} for i in range(len(panel))]
    export=[];opening_audits=[];prefixes=[]
    for i,pair in enumerate(pairs):
        public={"index":i};openings={}
        for e,row in pair.items():
            for key in ("outcome","floor","steps",*TIMES):public[f"{e}_{key}"]=row.get(key)
            if row["outcome"] not in ("win","loss"):continue
            path=root/"observations"/f"formal-{i:03}-{e}.bin.gz"
            openings[e]=public_openings(path,vocab)
        aligned=(compare_openings(openings["original"],openings["corrected"],pair["original"]["network_input_hashes"],
                 pair["corrected"]["network_input_hashes"]) if "original" in openings and "corrected" in openings else {})
        opening_audits.append(aligned)
        for screen,detail in aligned.items():
            for k in ("same_candidate_set","same_chosen","same_hand","same_floor","exact_model_tensors"):
                public[screen.lower()+"_"+k]=detail[k]
        paths=[root/"observations"/f"formal-{i:03}-{e}.bin.gz" for e in ("legacy","corrected")]
        if "legacy" in openings and "corrected" in openings:
            prefix,reason=simulator_prefix(*paths)
            public["sim_identical_input_and_action_prefix"]=prefix;public["sim_prefix_stop"]=reason
            prefixes.append((prefix,reason))
        export.append(public)
    engines={e:metrics([p[e] for p in pairs]) for e in ENGINES}
    opening_stats={}
    for screen in ("EVENT","COMBAT"):
        details=[v[screen] for v in opening_audits if screen in v]
        if not details:continue
        counts={k:dict(Counter(str(v[k]) for v in details)) for k in ("same_candidate_set","same_chosen","same_hand","same_floor","exact_model_tensors")}
        flags=Counter(k for v in details for k in v["differing_model_fields"])
        counts["differing_model_fields"]=dict(flags)
        counts["matched_candidates_and_chosen"]=sum(v["same_candidate_set"] is True and v["same_chosen"] is True for v in details)
        counts["same_candidates_different_chosen"]=sum(v["same_candidate_set"] is True and v["same_chosen"] is False for v in details)
        counts["mean_rows"]={k:mean(v[k] for v in details) for k in ("left_calc_rows","right_calc_rows","left_struct_rows","right_struct_rows")}
        opening_stats[screen]=dict(n=len(details),**counts)
    workers=[json.loads(p.read_bytes()) for p in sorted((root/"workers").glob("*.json"))]
    result=dict(panel_sha256=cfg["panel_sha256"],n=len(panel),warmup=len(warm),warmup_episodes=len(warm_rows),engines=engines,
        paired={a+"_vs_"+b:compare_times(pairs,a,b) for a,b in (("original","corrected"),("original","legacy"),("legacy","corrected"))},
        original_vs_corrected_openings=opening_stats,old_vs_corrected_prefix=dict(stops=dict(Counter(r for _,r in prefixes)),
            lengths=distribution([n for n,_ in prefixes]) if prefixes else None),model_load_s=distribution([w["load_model_s"] for w in workers]),
        threads=list(sorted({(w["torch_threads"],w["torch_interop_threads"]) for w in workers})),wall_s=quit_info["wall_s"])
    out.mkdir(parents=True,exist_ok=True)
    with (out/"timing.csv").open("w",encoding="utf-8",newline="") as stream:
        columns=list(dict.fromkeys(k for row in export for k in row))
        w=csv.DictWriter(stream,fieldnames=columns,lineterminator="\n");w.writeheader();w.writerows(export)
    (out/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(dict(n=len(panel),csv_sha256=sha(out/"timing.csv"),summary_sha256=sha(out/"summary.json"))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","root","out"):p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args();summary(args.base.resolve(strict=True),args.root.resolve(strict=True),args.out)
