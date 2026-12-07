"""Verify both simulator prefix hashes and the original reward condition for one gold A/B."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

if __package__:
    from .original import read_trace
    from .protocol import key
    from .run_panel import FLAGS
else:
    from original import read_trace
    from protocol import key
    from run_panel import FLAGS


def check(trace, before, after, rule):
    control, fixed = (json.loads(p.read_bytes()) for p in (before, after))
    with trace.open("rb") as stream:
        reference = file_digest(stream, "sha256").hexdigest()
    rows = iter(read_trace(trace))
    header = next(rows)
    for report in (control, fixed):
        if (report["original_trace_sha256"] != reference or
            (report["character"], report["panel_index"]) != (header["character"], header["panel_index"])):
            raise ValueError("Reference identity mismatch")
    old, new = (r["simulator_assemblies_sha256"] for r in (control, fixed))
    unchanged = "PolicyProbe.dll" if rule == "aubergine" else "Sts2Sim.Core.dll"
    if old == new or old[unchanged] != new[unchanged]:
        raise ValueError("The A/B changed the wrong component")
    a, b = (r["matched_original_steps"] for r in (control, fixed))
    field = control["first_difference"].get("first_field") or {}
    if field.get("path") != "public.gold" or b <= a:
        raise ValueError("The original gold mismatch did not advance")
    digest = sha256()
    for seq in range(b):
        row = next(rows)
        if seq == a:
            frame = row["frame"]
            if digest.hexdigest() != control["actions_sha256"] or frame.get("screen") != "reward_list":
                raise ValueError("Unexpected control prefix or reward surface")
            if rule == "aubergine":
                if (frame["public"]["act"] != 3 or "AMETHYST_AUBERGINE" not in frame["public"]["relics"] or
                    field["original"] >= field["simulator"] or any(act[0]=="claim" for act in frame["actions"])):
                    raise ValueError("Expected the empty Act III reward page with Amethyst Aubergine")
            elif (FLAGS[header["character"]] & (1 << 13) or field["original"] <= field["simulator"] or
                  not any(act[:3] == ["claim", "Relic", ["relic", "BOWLER_HAT"]] for act in frame["actions"])):
                raise ValueError("Expected a Bowler Hat offer with native PublicInputsV2 disabled")
        digest.update((key(row["chosen"]) + "\n").encode())
    if digest.hexdigest() != fixed["actions_sha256"]:
        raise ValueError("The fixed action prefix differs from the original")
    return {"rule":rule, "control_matched":a, "fixed_matched":b, "next_status":fixed["first_difference"]["status"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "before", "after"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--rule", choices=("aubergine", "bowler"), required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.trace, args.before, args.after, args.rule)))
