"""Join the final replay with the signed public panel and validate every paired terminal."""
import argparse
import csv
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "reference", "reports", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    for name in ("panel", "control", "build", "reference-sha"):
        parser.add_argument("--"+name, required=True)
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    scripts = base/"diagnostics/builds"/args.build/"examples/sts2_lockstep"
    sys.path.insert(0, str(scripts))
    from diagnose_panel import check_build
    from run_panel import ROLES, load_panel
    load_panel(base/"panel/formal.txt", args.panel)
    assemblies = check_build(scripts.parents[1], base)
    control_assemblies = check_build(base/"diagnostics/builds"/args.control, base)
    if digest(args.reference) != args.reference_sha:
        raise ValueError("Unexpected original public table")
    all_pairs = {(role, index) for role in ROLES for index in range(1000)}
    counts = Counter()
    roles = {name: Counter() for name in ROLES}
    fields = ("panel_index","character","old_matched","new_matched","new_status","new_field")
    with args.reference.open(newline="") as source, tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp)/"pairs.csv"
        with dest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(fields)
            for row in csv.DictReader(source):
                role, index = row["character"], int(row["panel_index"])
                all_pairs.remove((role, index))
                tag = f"{index:06}"
                bundle = base/"diagnostics/results"/args.panel/args.control/role/tag
                receipt = json.loads((bundle/"receipt.json").read_bytes())
                if (receipt["panel_sha256"], receipt["build_sha256"], receipt["character"], receipt["panel_index"],
                    receipt["report_sha256"]) != (args.panel,args.control,role,index,digest(bundle/"replay.json")):
                    raise ValueError("Previous signed receipt does not match")
                previous = json.loads((bundle/"replay.json").read_bytes())
                current = json.loads((args.reports/args.build/role/(tag+".json")).read_bytes())
                original_count = int(row["original_decisions"])
                for report, binaries in ((previous, control_assemblies), (current, assemblies)):
                    if (report["mode"], report["character"], report["panel_index"], report["original_trace_sha256"],
                        report["simulator_assemblies_sha256"]) != ("replay",role,index,receipt["trace_sha256"],binaries):
                        raise ValueError("Replay report originates from another input or build")
                    finding = report["first_difference"]
                    matched = report["matched_original_steps"]
                    if not 0 <= matched <= original_count or receipt["original_decisions"] != original_count:
                        raise ValueError("Invalid original decision count")
                    if finding["status"] == "matched_terminal" and (
                            matched, finding["outcome"],finding["floor"],finding["hp"]) != (
                            original_count,row["result"],int(row["floor"]),int(row["hp"])):
                        raise ValueError("Terminal differs from the original score table")
                old, new = (r["matched_original_steps"] for r in (previous,current))
                was = previous["first_difference"]["status"]
                now = finding["status"]
                if (old,was) != (int(row["replay_matched_decisions"]),row["replay_status"]):
                    raise ValueError("Control differs from the signed public table")
                if old == new and previous["actions_sha256"] != current["actions_sha256"]:
                    raise ValueError("Same-length action prefixes differ")
                stats = dict(total=1,terminal=int(now=="matched_terminal"),lost=int(was=="matched_terminal" and now!=was),
                             gained=int(now=="matched_terminal" and now!=was),longer=int(new>old),shorter=int(new<old),
                             old_steps=old,new_steps=new,original_decisions=original_count)
                roles[role].update(stats)
                counts.update(stats)
                field = (finding.get("first_field") or {}).get("path") or finding.get("path") or finding.get("screen") or ""
                writer.writerow((index,role,old,new,now,field))
        if all_pairs:
            raise ValueError("Incomplete six-character panel")
        os.link(dest,args.output)
    print(json.dumps(dict(sha256=digest(args.output),summary=counts,roles=roles),sort_keys=True))


if __name__ == "__main__":
    main()
