"""Compare corresponding public Neow offer rows and reproduce their logits from frozen model observations."""
import argparse
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))


def analyze(base,root,output):
    from sts2_timing.measured_policy import MeasuredPolicy,observations
    measured=MeasuredPolicy(base)
    from spire.schema import ActionCol as A, G, Kind, OptionCol as O, RefCol as E, RelicCol as R, Table as T
    stored_finish=measured.policy.actor.finish
    last=[]
    def score(handle):
        result=stored_finish(handle)
        last[:]=result.logits[0].tolist()
        return result
    measured.policy.actor.finish=score
    def event(index,engine):
        prefix=f"formal-{index:03}-{engine}"
        actual=json.loads((root/"episodes"/(prefix+".json")).read_bytes())
        measured.reset()
        for frame,slot in observations(root/"observations"/(prefix+".bin.gz")):
            live=measured.choose(frame)
            if slot!=live:raise ValueError("Offline reproduction changed an actual logged action")
            if Kind(int(frame.gvals[G.KIND])).name!="EVENT":continue
            if measured.vocab.name("event",int(frame.gvals[G.EVENT_ID]))!="NEOW":raise ValueError("Unexpected first event")
            if measured.openings["EVENT"]!=actual["network_input_hashes"]["EVENT"]:
                raise ValueError("Actual inference inputs differ from in-memory reproduction")
            options, identities=[],[]
            for a in frame.table(T.ACTIONS):
                i=int(a[A.SRC_ROW])
                if a[A.SRC_TABLE]!=T.OPTIONS:raise ValueError("Unexpected non-offer at the initial event")
                row=frame.table(T.OPTIONS)[i]
                if row[O.REF_TABLE]!=T.RELICS:raise ValueError("Unresolved Neow option")
                ident=measured.vocab.name("relic",int(frame.table(T.RELICS)[int(row[O.REF_ROW]),R.RELIC_ID]))
                identities.append(ident)
                refs=[(int(r[E.CATEGORY]),int(r[E.VOCAB_ID])) for r in frame.table(T.REFS) if r[E.OWNER_TABLE]==T.OPTIONS and r[E.OWNER_ROW]==i]
                options.append(dict(id=ident,pos=int(row[O.POS]),kind=int(row[O.KIND]),key=measured.vocab.name("event_option_key",int(row[O.KEY_ID])),
                    flags=int(row[O.FLAGS]),ref_table=int(row[O.REF_TABLE]),ref_id=ident,var_count=int(row[O.VAR_CNT]),
                    ref_count=int(row[O.REF_CNT]),linked_refs=refs))
            if len(set(identities))!=len(options):raise ValueError("Repeated visible relic identity")
            return dict(seq=frame.step_id,actions=identities,chosen=identities[slot],scores={id:round(last[j],5) for j,id in enumerate(identities)},
                        options=options,event_flags=int(frame.gvals[G.EVENT_FLAGS]),rows={t.name:len(frame.table(t)) for t in T},
                        calc=sum(frame.cc_rows or ()),structured_refs=frame.sr_rows,public_tables=list(frame.pub_rows or ()))
        raise ValueError("Missing Neow decision")
    counts=Counter();table_changes=Counter();means=defaultdict(list);example=None
    for i in range(24):
        a,b=(event(i,name) for name in ("original","corrected"))
        if set(a["actions"])!=set(b["actions"]):raise ValueError("Different opening offers")
        counts["same_row_order"]+=a["actions"]==b["actions"]
        counts["same_chosen"]+=a["chosen"]==b["chosen"]
        counts["same_ancient_flags"]+=a["event_flags"]==b["event_flags"]
        counts["same_seq"]+=a["seq"]==b["seq"]
        for field in ("id","pos","kind","key","flags","ref_table","ref_id","var_count","ref_count","linked_refs"):
            left={x["id"]:x[field] for x in a["options"]}
            right={x["id"]:x[field] for x in b["options"]}
            counts["different_"+field]+=left!=right
        for name in a["rows"]:
            table_changes[name]+=a["rows"][name]!=b["rows"][name]
        for side,data in (("original",a),("corrected",b)):
            for name in ("VARS","REFS","OPTIONS"):means[side+"_"+name].append(data["rows"][name])
            means[side+"_calc"].append(data["calc"])
        if a["chosen"]!=b["chosen"] and example is None:
            example=dict(index=i,original=a,corrected=b)
    out=dict(n=24,counts=dict(counts),table_count_changes=dict(table_changes),
             means={k:sum(v)/len(v) for k,v in means.items()},example=example)
    output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k!="example"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("base","root","out"):p.add_argument("--"+f,type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077);analyze(a.base.resolve(),a.root.resolve(),a.out)
