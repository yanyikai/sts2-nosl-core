"""Compare the visible intent rows against a frozen original at its first divergent action."""
import argparse
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from .compare import replay_one, verified_dispatch
    from .original import read_trace
else:
    from compare import replay_one, verified_dispatch
    from original import read_trace


def verify(args):
    seeds = args.panel.read_text(encoding="utf-8-sig").splitlines()
    if args.index not in verified_dispatch([args.ledger], seeds, args.role):
        raise ValueError("The trace has no matching original A10 dispatch.")
    with args.trace.open("rb") as stream:
        reference = hashlib.file_digest(stream, "sha256").hexdigest()
    reports = []
    for label, host in (("control", args.control), ("patched", args.patch)):
        report = args.output / f"{args.role}-{args.index:06}-{label}.json"
        replay_one(args.trace, seeds[args.index], args.index, args.role, args.dotnet,
                   host, report, reference_sha256=reference)
        reports.append(json.loads(report.read_bytes()))
    before, after = reports
    seq = before["matched_original_steps"]
    field = before["first_difference"].get("first_field") or {}
    matched = re.fullmatch(r"public.enemies\[(\d+)\]\[4\]\.length", field.get("path", ""))
    if not matched or after["matched_original_steps"] <= seq:
        raise AssertionError("The control must first diverge in intent count and the patched run must pass that frame.")
    original = next(row for row in read_trace(args.trace) if row.get("seq") == seq)
    enemies = original["frame"]["public"]["enemies"]
    if field["original"] != len(enemies[int(matched[1])][4]):
        raise AssertionError("The control report and frozen frame disagree about the intent count.")
    return {"role": args.role, "index": args.index, "screen": original["frame"]["screen"],
            "original_intents": [[enemy[0], len(enemy[4])] for enemy in enemies],
            "control_field": field, "control_matched": seq,
            "patched_matched": after["matched_original_steps"],
            "next_status": after["first_difference"]["status"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "trace", "ledger", "dotnet", "control", "patch", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--role", required=True)
    parser.add_argument("--index", required=True, type=int)
    print(json.dumps(verify(parser.parse_args())))
