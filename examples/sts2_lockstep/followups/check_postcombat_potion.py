"""Verify frozen post-combat potion exceptions with the same front end and a separately patched core."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import replay_one, verified_dispatch
from original import read_trace
from protocol import key
from run_panel import load_panel


def check(folder, old, args, seeds, role, baseline):
    ix = old["panel_index"]
    trace = folder / "projected.jsonl.gz"
    with trace.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != old["original_trace_sha256"] or digest != json.loads((folder / "receipt.json").read_bytes())["trace_sha256"]:
        raise ValueError("Original trace or receipt differs")
    path = args.output / role / f"{ix:06d}.json"
    if not path.exists():
        replay_one(trace, seeds[ix], ix, role, args.dotnet, args.host, path, reference_sha256=digest)
    new = json.loads(path.read_bytes())
    if new["original_trace_sha256"] != digest:
        raise ValueError("Report for a different original trace")
    o, n = (r["simulator_assemblies_sha256"] for r in (old, new))
    if o == n or o["PolicyProbe.dll"] != n["PolicyProbe.dll"]:
        raise ValueError("Expected one changed core and an unchanged probe")
    i, j = [r["matched_original_steps"] for r in (old, new)]
    if (baseline and j != i) or (not baseline and j <= i):
        raise ValueError("Control changed or original exception was not crossed")
    actions = sha256()
    old_at = None
    rows = iter(read_trace(trace))
    next(rows)
    potion_in_combat = False
    for seq in range(j + 1):
        if seq == i and actions.hexdigest() != old["actions_sha256"]:
            raise ValueError("Old prefix hash mismatch")
        if seq == j:
            if actions.hexdigest() != new["actions_sha256"]:
                raise ValueError("New prefix hash mismatch")
            break
        row = next(rows)
        if row["frame"]["screen"] == "combat" and row["chosen"][0] == "potion":
            potion_in_combat = True
        if seq == i: old_at = (row["frame"]["screen"], row["chosen"][0])
        actions.update((key(row["chosen"]) + "\n").encode())
    status = new["first_difference"]["status"]
    if baseline:
        if not potion_in_combat or status != "matched_terminal" or new["first_difference"] != old["first_difference"]:
            raise ValueError("Expected a stable natural terminal and a real in-combat potion")
    elif old_at != ("reward_list", "potion") or "CombatRecordingObserver.EnsureTurnStarted" not in old["first_difference"].get("reason",""):
        raise ValueError("Expected the original to choose a potion on the post-combat reward sheet")
    return {"control":baseline, "role":role, "index":ix, "before":i, "after":j, "next":status}


def main(args):
    seeds = load_panel(args.panel, args.panel_sha)
    cases = []
    controls = {}
    for p in sorted(args.results.glob("*/*/replay.json")):
        r = json.loads(p.read_bytes())
        k = r["first_difference"]["status"]
        role = r["character"]
        if k == "simulator_or_transport_error":
            cases.append((p.parent, r, role, False))
        elif k == "matched_terminal" and role in ("SILENT","IRONCLAD") and role not in controls:
            if any(row.get("chosen", [None])[0] == "potion" and row["frame"].get("screen") == "combat"
                   for row in read_trace(p.with_name("projected.jsonl.gz")) if row["type"] == "step"):
                controls[role] = (p.parent, r, role, True)
    ledger = {}
    results = []
    for f, r, role, baseline in [*cases, *controls.values()]:
        if role not in ledger:
            ledger[role] = verified_dispatch((args.shards / role).glob("*/result/dispatched.jsonl"), seeds, role)
        if r["panel_index"] not in ledger[role]:
            raise ValueError("Original dispatch is missing")
        results.append(check(f, r, args, seeds, role, baseline))
    print(json.dumps({"checked":results, "next_status":dict(Counter(r["next"] for r in results if not r["control"]))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "panel", "shards", "dotnet", "host", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--panel-sha", required=True)
    main(parser.parse_args())
