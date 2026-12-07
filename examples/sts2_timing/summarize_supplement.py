"""Join the simulator-only supplement to the completed triplet's anonymous public export."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from sts2_timing.compare_inputs import simulator_prefix
from sts2_timing.run import load_panel,sha
from sts2_timing.summarize_triplet import TIMES,compare_times,metrics


def summarize(base,root,extra,out):
    cfg=json.loads((root/"triplet-config.json").read_bytes())
    panel=load_panel(root,"panel",cfg["panel_sha256"])
    meta=json.loads((extra/"config.json").read_bytes())
    ended=json.loads((extra/"exit.json").read_bytes())
    if (meta["parent_sha"]!=sha(root/"triplet-config.json") or meta["sha256"]!=sha(extra/"host/Sts2Sim.Core.dll") or
            not ended["frozen"] or any(ended["codes"])):raise ValueError("Supplement provenance or terminal status failed")
    if len(list((extra/"episodes").glob("formal-*.json")))!=len(panel):raise ValueError("Incomplete supplement")
    sys.path.insert(0,str(base/"original/spirenet-2.1/py"))
    pairs=[];stops=Counter()
    with (root/"public/timing.csv").open(newline="",encoding="utf-8") as source: export=list(csv.DictReader(source))
    if [int(r["index"]) for r in export]!=list(range(len(panel))):raise ValueError("Invalid parent CSV sequence")
    for i,seed in enumerate(panel):
        key=f"formal-{i:03}"
        claim=json.loads((extra/"starts"/(key+"-latest")).read_bytes())
        row=json.loads((extra/"episodes"/(key+"-latest.json")).read_bytes())
        if (claim["seed"],claim["index"],row["index"],row["cpu"],row["stage"],row["engine"])!=(seed,i,i,cfg["cpus"][i%6],"formal","latest"):
            raise ValueError("Supplement does not match the registered sample/core")
        if row["outcome"] not in ("win","loss") or sum(row["steps_by_screen"].values())!=row["steps"]:
            raise ValueError("Unexpected simulator termination or step count")
        pair={e:json.loads((root/"episodes"/(key+f"-{e}.json")).read_bytes()) for e in ("corrected","original")}
        pair["latest"]=row;pairs.append(pair)
        for field in ("outcome","floor","steps",*TIMES):export[i]["latest_"+field]=row[field]
        a=root/"observations"/(key+"-corrected.bin.gz");b=extra/"observations"/(key+"-latest.bin.gz")
        n,why=simulator_prefix(a,b)
        if why=="identical_decisions" and (row["outcome"],row["floor"])!=(pair["corrected"]["outcome"],pair["corrected"]["floor"]):
            why="terminal"
        export[i]["corrected_latest_identical_prefix"]=n;export[i]["corrected_latest_prefix_stop"]=why
        stops[why]+=1
    summary=json.loads((root/"public/summary.json").read_bytes())
    summary["engines"]["latest"]=metrics([p["latest"] for p in pairs])
    summary["supplement"]=dict(core_sha256=meta["sha256"],corrected_vs_latest_stops=dict(stops),
        original_vs_latest=compare_times(pairs,"original","latest"),corrected_vs_latest=compare_times(pairs,"corrected","latest"),
        order="separate run after all triplet timing and its summary")
    out.mkdir(exist_ok=True,parents=True)
    with (out/"timing.csv").open("w",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(export[0]),lineterminator="\n");w.writeheader();w.writerows(export)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(dict(n=len(panel),csv_sha256=sha(out/"timing.csv"),summary_sha256=sha(out/"summary.json"))))


def read_public_pairs(path):
    """Reuse the private run's paired estimators with only the anonymous CSV columns."""
    engines = ("original", "legacy", "corrected", "latest")
    pairs = []
    with path.open(encoding="utf-8", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if int(row["index"]) != index:
                raise ValueError("Duplicated or missing public timing index")
            pair = {}
            for engine in engines:
                prefix = engine + "_"
                result = row[prefix + "outcome"]
                if result not in ("win", "loss"):
                    raise ValueError("Expected a natural terminal in this timing release")
                pair[engine] = dict(outcome=result, floor=int(row[prefix + "floor"]),
                                    steps=int(row[prefix + "steps"]), steps_by_screen={},
                                    **{field: float(row[prefix + field]) for field in TIMES})
            pairs.append(pair)
    if len(pairs) != 24:
        raise ValueError("Expected the 24 publicly reported indices")
    by_engine = {engine: metrics([pair[engine] for pair in pairs]) for engine in engines}
    for group in by_engine.values():
        # The public timing sheet does not break down actions by screen.
        group.pop("steps_by_screen")
    comparisons = (("original", "legacy"), ("original", "corrected"), ("legacy", "corrected"),
                   ("original", "latest"), ("corrected", "latest"))
    return {"engines": by_engine, "paired": {f"{left}_vs_{right}": compare_times(pairs, left, right)
                                             for left, right in comparisons}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Recompute paired timing directly from the published CSV.")
    for key in ("base", "root", "extra", "out"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    private = (args.base, args.root, args.extra, args.out)
    if args.csv and not any(private):
        print(json.dumps(read_public_pairs(args.csv), indent=2, allow_nan=False))
    elif not args.csv and all(private):
        summarize(args.base.resolve(), args.root.resolve(), args.extra.resolve(), args.out)
    else:
        parser.error("Choose --csv alone or specify all four private archive paths")
