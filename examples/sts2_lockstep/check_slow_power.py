"""Regression for the displayed Slow percentage in an archived Ironclad pilot fight."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from .compare import replay_one, verified_dispatch
else:
    from compare import replay_one, verified_dispatch


def verify(args):
    character, index = "IRONCLAD", 9
    panel = args.panel.read_text(encoding="utf-8-sig").splitlines()
    if index not in verified_dispatch([args.ledger], panel, character):
        raise ValueError("No original pilot dispatch for this index.")
    with gzip.open(args.trace, "rt", encoding="utf-8") as stream:
        original = [json.loads(line) for line in stream]
    observed = []
    for row in original:
        if row.get("type") != "step" or not 57 <= row["seq"] <= 68:
            continue
        state = row["frame"]["public"]
        monster = state["enemies"][0]
        if state["floor"] != 7 or monster[0] != "BYGONE_EFFIGY":
            raise AssertionError("Expected the archived floor 7 Bygone Effigy fight.")
        observed.append(dict(monster[5])["SLOW_POWER"])
    expected = [0, 10, 0, 10, 20, 0, 10, 20, 0, 10, 20, 0]
    if observed != expected:
        raise AssertionError(f"Unexpected original Slow sequence: {observed}")
    with args.trace.open("rb") as f:
        ref = hashlib.file_digest(f, "sha256").hexdigest()
    if args.control.read_bytes() != args.patch.read_bytes():
        raise ValueError("Both builds must use exactly the same PolicyProbe.dll.")
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for label, host in (("control", args.control), ("patch", args.patch)):
        report = args.output / f"ironclad-000009-{label}.json"
        replay_one(args.trace, panel[index], index, character, args.dotnet, host, report, reference_sha256=ref)
        reports.append(json.loads(report.read_bytes()))
    control, fixed = reports
    field = {"path": "public.enemies[0][5][0][1]", "original": 0, "simulator": 1}
    if control["matched_original_steps"] != 57 or control["first_difference"].get("first_field") != field:
        raise AssertionError("The control failed to reproduce the original Slow display mismatch.")
    if fixed["matched_original_steps"] < 69:
        raise AssertionError("Expected every visible action and value to match through the whole fight.")
    return {"control_matched": 57, "fixed_matched": fixed["matched_original_steps"],
            "slow_by_step": observed, "last_fight_step": 68}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dotnet", "control", "patch", "panel", "ledger", "trace", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    if sys.platform != "linux":
        p.error("Run on the designated Linux environment.")
    print(json.dumps(verify(p.parse_args())))
