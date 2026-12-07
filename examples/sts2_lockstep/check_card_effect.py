"""Check one card's real damage or block against a frozen original and two simulator cores."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .compare import replay_one, verified_dispatch
    from .original import read_trace
else:
    from compare import replay_one, verified_dispatch
    from original import read_trace


def verify(args):
    panel = args.panel.read_text(encoding="utf-8-sig").splitlines()
    if args.index not in verified_dispatch([args.ledger], panel, args.role):
        raise ValueError("The original A10 dispatch does not match the panel.")
    if args.control.read_bytes() != args.patch.read_bytes():
        raise ValueError("Both cases require the same PolicyProbe.dll.")
    with args.trace.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    reports = []
    for label, host in (("control", args.control), ("patch", args.patch)):
        out = args.output / f"{args.role}-{args.index:06}-{label}.json"
        replay_one(args.trace, panel[args.index], args.index, args.role, args.dotnet, host, out,
                   reference_sha256=digest)
        reports.append(json.loads(out.read_bytes()))
    before, after = reports
    seq = before["matched_original_steps"]
    field = before["first_difference"].get("first_field") or {}
    if after["matched_original_steps"] <= seq or field.get("path") != args.field:
        raise AssertionError("Expected the displayed HP or block difference to be resolved.")
    previous = next(row for row in read_trace(args.trace) if row.get("seq") == seq - 1)
    action = previous["chosen"]
    if action[0] != "play" or previous["frame"]["public"]["hand"][action[1]][0] != args.card:
        raise AssertionError("Expected the original player to have played the specified card.")
    return dict(role=args.role, index=args.index, card=args.card, first_field=field,
                control_matched=seq, fixed_matched=after["matched_original_steps"],
                next_difference=after["first_difference"]["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "panel", "ledger", "dotnet", "control", "patch", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    for name in ("role", "card", "field"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(verify(parser.parse_args())))
