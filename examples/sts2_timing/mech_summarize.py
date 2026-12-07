"""Publish anonymized paired engine timings and recompute their weighted per-transition estimates."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import random
from statistics import median


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def export(work):
    data={}
    base=work.parent.parent
    formal=digest(base/"panel/formal.txt")
    diagnostic=(base/"diagnostics/concluding-build.txt").read_text().strip()
    for batch,n in (("panel",18),("archive",24),("warmup",6)):
        files=sorted((work/"sim-final"/batch).glob("*/metrics.json"))
        if len(files)!=n:
            raise ValueError(f"{batch} has {len(files)} of {n} required measurements")
        data[batch]=[json.loads(p.read_bytes()) for p in files]
        for row in data[batch]:
            index,role=row["index"],row["role"]
            if batch=="archive":
                source=base/"diagnostics/results"/formal/diagnostic/role/f"{index:06}"/"projected.jsonl.gz"
            else:
                source=work/"original"/batch/f"{index:03}-{role}"/"trace"/role/f"{index:06}.jsonl.gz"
            with gzip.open(source,"rt",encoding="utf-8") as stream:
                header=json.loads(next(stream))
                if (header["character"],header["panel_index"])!=(role,index):
                    raise ValueError("Floor records concern a different original")
                for seq,line in enumerate(stream):
                    frame=json.loads(line)["frame"]
                    if seq==row["validated_transitions"]:
                        row["last_matched_floor"]=frame["public"]["floor"]
                if frame["type"]!="terminal" or seq!=row["original_decisions"]:
                    raise ValueError("Incomplete original terminal or wrong decision count")
                row["original_terminal_floor"]=frame["public"]["floor"]
    for row in data["panel"]+data["warmup"]:
        if row["original_profile_frames"]!=row["original_decisions"]+1:
            raise ValueError("Original native profile must cover every decision and the terminal observation")
    targets=json.loads((work/"archive-selection.json").read_bytes())
    for row in data["archive"]:
        selection=next(t for t in targets if (t["role"],t["index"])==(row["role"],row["index"]))
        row.update(length_quantile=selection["quantile"],eligible_archived=selection["eligible"])
        if row["status"]!="matched_terminal" or row["validated_transitions"]!=selection["original_steps"]:
            raise ValueError("Archived terminal or action count changed")
    names={"sim_core":work.parent/"combined/host/Sts2Sim.Core.dll","sim_host":work.parent/"combined/host/PolicyProbe.dll",
           "clock_host":work/"probe-final/host/PolicyProbe.dll","formal_panel":work/"panel.txt","warmup_panel":work/"warmup.txt"}
    data["sha256"]={k:digest(p) for k,p in names.items()}
    data["sha256"].update(archived_formal_panel=formal,archived_diagnostic_build=diagnostic)
    data["cpu"]={k:v for k,v in json.loads((work/"hardware-panel.json").read_bytes()).items() if k!="node"}
    return data


def ratio_ci(rows):
    by_role=defaultdict(list)
    for r in rows:
        by_role[r["role"]].append(r)
    rng=random.Random(20261203)
    ratios=[]
    for _ in range(5000):
        s=[rng.choice(group) for group in by_role.values() for _ in group]
        ratios.append(sum(r["original_pipe_ns"] for r in s)/sum(r["sim_pipe_ns"] for r in s))
    ratios.sort()
    return [ratios[124],ratios[4874]]


def describe(rows):
    total=lambda k:sum(r[k] for r in rows)
    n=total("validated_transitions")
    def ms(k):
        return total(k)/n/1e6
    r={"games":len(rows),"terminal_games":sum(x["status"]=="matched_terminal" for x in rows),
       "original_decisions":total("original_decisions"),"matched_action_count":total("matched_actions"),
       "validated_transitions":n, "sim_native_steps":total("sim_native_steps"),"statuses":dict(Counter(x["status"] for x in rows)),
       "sim_pipe_ms":ms("sim_pipe_ns"),"sim_timed_pipe_ms":ms("sim_instrumented_pipe_ns"),
       "sim_core_wall_ms":ms("sim_advance_ns"),"sim_core_thread_lower_ms":ms("sim_thread_cpu_ns"),
       "sim_core_cpu_upper_ms":ms("sim_thread_cpu_ns")+ms("sim_cross_process_cpu_ns"),
       "sim_core_process_cpu_ms":ms("sim_process_cpu_ns"),"cross_thread_segments":total("sim_crosses"),
       "direct_bridge_prompts":total("sim_direct_prompts")}
    for field in ("last_matched_floor","original_terminal_floor"):
        floors=[x[field] for x in rows]
        r[field]=[min(floors),median(floors),max(floors)]
    if "original_pipe_ns" in rows[0]:
        r.update(original_pipe_ms=ms("original_pipe_ns"),pipe_original_over_sim=total("original_pipe_ns")/total("sim_pipe_ns"),
                 pipe_ratio_ci95=ratio_ci(rows))
        if r["terminal_games"]==len(rows):
            r["original_answer_to_boundary_cpu_ms"]=ms("original_answer_to_boundary_cpu_ns")
            r["original_phases_wall_ms"]={k:sum(x["original_phases"][k][1] for x in rows)/n/1e6
                                         for k in rows[0]["original_phases"]}
            r["core_cpu_ratio_bounds"]=[r["original_answer_to_boundary_cpu_ms"]/r[k]
                                        for k in ("sim_core_cpu_upper_ms","sim_core_thread_lower_ms")]
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--work",type=Path)
    source.add_argument("--data",type=Path)
    p.add_argument("--export",type=Path)
    p.add_argument("--csv",type=Path,help="Export one anonymous row per measured game, including warmups")
    a=p.parse_args()
    rows=export(a.work) if a.work else json.loads(a.data.read_bytes())
    if a.export:
        a.export.write_text(json.dumps(rows,separators=(",",":"),sort_keys=True)+"\n",encoding="utf-8")
    if a.csv:
        fields=("batch","index","role","status","original_decisions","matched_actions","validated_transitions","last_matched_floor",
                "original_terminal_floor","sim_native_steps","original_pipe_ns","sim_pipe_ns","sim_advance_ns","sim_thread_cpu_ns",
                "sim_crosses","sim_cross_process_cpu_ns","original_full_pipe_ns","original_answer_to_boundary_cpu_ns","action_digest")
        with a.csv.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fields,extrasaction="ignore",lineterminator="\n")
            writer.writeheader()
            for batch in ("panel","archive","warmup"):
                writer.writerows(rows[batch])
    panel=rows["panel"]
    for name, subset in (("all_new",panel),("whole_new",[r for r in panel if r["status"]=="matched_terminal"]),
                         ("archive",rows["archive"])):
        print(json.dumps({"sample":name,**describe(subset)},sort_keys=True))


if __name__=="__main__":
    main()
