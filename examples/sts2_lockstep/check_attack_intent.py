"""Replay two archived pilot traces to check single-player Weak attack previews on Linux."""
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


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(args, role, step, enemy):
    panel = args.panel.read_text(encoding="utf-8-sig").splitlines()
    ledger = args.ledgers / role / "dispatched.jsonl"
    if 0 not in verified_dispatch([ledger], panel, role):
        raise ValueError(f"Missing original dispatch for {role}")
    trace = args.traces / role / "000000.jsonl.gz"
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        rows = (json.loads(line) for line in stream)
        snapshot = next(r["frame"]["public"] for r in rows if r.get("seq") == step)
    creature = snapshot["enemies"][enemy]
    if (creature[0], creature[4][0], ["WEAK_POWER", 1] in creature[5]) != ("LEAF_SLIME_M", ["Attack", 6, 1], True):
        raise AssertionError(f"Unexpected original creature or Weak preview for {role}, step {step}")
    reference = digest(trace)
    reports = []
    for label, probe in (("tag", args.tag), ("patch", args.patch)):
        path = args.output / f"{role}.{label}.json"
        replay_one(trace, panel[0], 0, role, args.dotnet, probe, path, reference_sha256=reference)
        reports.append(json.loads(path.read_bytes()))
    tag, patch = reports
    expected = {"path": f"public.enemies[{enemy}][4][0][1]", "original": 6, "simulator": 9}
    if tag["first_difference"].get("first_field") != expected or tag["matched_original_steps"] != step:
        raise AssertionError(f"Tagged simulator failed to reproduce {role}'s recorded mismatch")
    if patch["matched_original_steps"] <= step:
        raise AssertionError(f"Patched simulator still differs at or before {role} step {step}")
    return {"character": role, "tag_matched": tag["matched_original_steps"],
            "patch_matched": patch["matched_original_steps"], "original_damage": 6,
            "tag_damage": 9, "patch_damage": 6,
            "next_field": (patch.get("first_difference") or {}).get("first_field")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("dotnet", "tag", "patch", "panel", "ledgers", "traces", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    if sys.platform != "linux":
        p.error("Replay on the designated Linux environment.")
    if digest(args.tag) != digest(args.patch):
        p.error("Both hosts must use the same PolicyProbe.dll.")
    args.output.mkdir(parents=True, exist_ok=True)
    for row in (("SILENT", 7, 1), ("REGENT", 14, 0)):
        print(json.dumps(verify(args, *row)), flush=True)


if __name__ == "__main__":
    main()
