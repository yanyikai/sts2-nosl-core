"""Check two frozen simulator reports against the original A10 final-act boss reward page."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

if __package__:
    from .original import read_trace
    from .protocol import key
else:
    from original import read_trace
    from protocol import key


def check(trace, before, after):
    old, new = [json.loads(path.read_bytes()) for path in (before, after)]
    with trace.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if any(r.get("original_trace_sha256") != digest for r in (old, new)):
        raise ValueError("Both reports must refer to this exact original")
    builds = [r["simulator_assemblies_sha256"] for r in (old, new)]
    if builds[0]["PolicyProbe.dll"] != builds[1]["PolicyProbe.dll"] or builds[0]["Sts2Sim.Core.dll"] == builds[1]["Sts2Sim.Core.dll"]:
        raise ValueError("Expected the same simulated front end and distinct cores")
    n0, n1 = old["matched_original_steps"], new["matched_original_steps"]
    first = old["first_difference"]
    if (first.get("original"), first.get("simulator")) != ("reward_list", "map") or n1 <= n0:
        raise ValueError("Expected the original-only reward screen to be crossed")
    rows = iter(read_trace(trace))
    header = next(rows)
    if any((r["character"], r["panel_index"]) != (header["character"], header["panel_index"]) for r in (old, new)):
        raise ValueError("Inconsistent frozen episode identities")
    previous = None
    actions = sha256()
    for i in range(n1):
        row = next(rows)
        if i == n0:
            frame = row["frame"]
            if (actions.hexdigest() != old["actions_sha256"] or previous != "combat" or
                frame["screen"] != "reward_list" or frame["public"]["act"] != 3 or
                ["leave"] not in frame["actions"] or any(a[0] == "claim" for a in frame["actions"])):
                raise ValueError("Expected the first matched next step at an empty act-three post-combat sheet")
        actions.update((key(row["chosen"]) + "\n").encode())
        previous = row["frame"]["screen"]
    if actions.hexdigest() != new["actions_sha256"]:
        raise ValueError("New accepted actions diverge from the original")
    return {"old_matched": n0, "new_matched": n1, "crossed_empty_sheet": True, "next_status": new["first_difference"]["status"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "before", "after"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.trace, args.before, args.after), sort_keys=True))
