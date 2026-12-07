"""Check a displayed power correction against an archived A10 original and two isolated simulator cores."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

if __package__:
    from .compare import replay_one, verified_dispatch
else:
    from compare import replay_one, verified_dispatch


def verify(args):
    seeds = args.panel.read_text(encoding="utf-8-sig").splitlines()
    if args.index not in verified_dispatch([args.ledger], seeds, args.role):
        raise ValueError("Archived dispatch does not match the panel.")
    if args.control.read_bytes() != args.patch.read_bytes():
        raise ValueError("Expected the same PolicyProbe.dll in both directories.")
    with args.trace.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    results = []
    for label, host in (("control", args.control), ("patch", args.patch)):
        path = args.output / f"{args.role}-{args.index:06}-{label}.json"
        replay_one(args.trace, seeds[args.index], args.index, args.role, args.dotnet, host, path,
                   reference_sha256=digest)
        results.append(json.loads(path.read_text()))
    control, patched = results
    first = control["matched_original_steps"]
    last = patched["matched_original_steps"]
    field = control["first_difference"].get("first_field") or {}
    if last <= first or field.get("original") == field.get("simulator"):
        raise AssertionError("The change did not advance the first displayed-value difference.")
    observed = []
    with gzip.open(args.trace, "rt", encoding="utf-8") as trace:
        for line in trace:
            row = json.loads(line)
            if row["type"] != "step" or not first <= row["seq"] < last:
                continue
            public = row["frame"]["public"]
            if args.owner == "player":
                powers = public.get("player_powers", [])
            else:
                powers = next((e[5] for e in public.get("enemies", []) if e[0] == args.owner), [])
            for power, value in powers:
                if power == args.power:
                    observed.append([row["seq"], value])
    if not observed or observed[0] != [first, field["original"]]:
        raise AssertionError("The frozen first difference was not the requested displayed power.")
    return {"role":args.role, "index":args.index, "control_matched":first, "patched_matched":last,
            "control_value":field["simulator"], "visible_values":observed,
            "next_difference":patched["first_difference"]["status"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "panel", "ledger", "dotnet", "control", "patch", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--index", required=True, type=int)
    for name in ("role", "owner", "power"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(verify(parser.parse_args())))
