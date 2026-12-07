"""Summarize finalized diagnostic receipts by visible screen and mismatch, without disclosing seeds or traces."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median

if __package__:
    from .run_panel import ROLES
else:
    from run_panel import ROLES


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scope(trace, index):
    with gzip.open(trace, "rb") as stream:
        if json.loads(next(stream)).get("type") != "start":
            raise ValueError("Missing original trace header")
        for position, line in enumerate(stream):
            if position == index:
                row = json.loads(line)
                if row["seq"] != index:
                    raise ValueError("Original trace sequence has a gap")
                frame = row["frame"]
                return frame.get("screen", frame["type"]), (frame.get("public") or {}).get("floor")
    raise ValueError("Original decision ordinal exceeds the private visible projection")


def labelfield(first):
    if first["status"] == "candidate_difference":
        def verbs(name):
            return ",".join(sorted({action[0] for action, amount in first[name]})) or "none"
        return f"original={verbs('original_only')} sim={verbs('simulator_only')}"
    if first["status"] == "screen_difference":
        return f"{first['original']} -> {first['simulator']}"
    value = (first.get("first_field") or {}).get("path") or first.get("path") or ""
    # Enemy, card, power and intent entries are heterogeneous tuples. Normalize
    # entity indices, preserving which semantic field within each tuple differed.
    def member(pattern, fields, path):
        part = re.match(pattern, path)
        if not part: return path
        prefix, col, rest = part.groups()
        return prefix + "[]." + fields.get(int(col), "field_" + col) + rest
    value = member(r"^(public\.enemies)\[\d+\]\[(\d+)\](.*)$",
                   {0:"id",1:"hp",2:"max_hp",3:"block",4:"intents",5:"powers"}, value)
    value = member(r"^(public\.enemies\[\]\.intents)\[\d+\]\[(\d+)\](.*)$", {0:"type",1:"single_damage",2:"hits"}, value)
    value = member(r"^(public\.(?:enemies\[\]\.powers|player_powers))\[\d+\]\[(\d+)\](.*)$", {0:"id",1:"amount"}, value)
    value = member(r"^(public\.(?:hand|draw|discard|exhaust|deck))\[\d+\]\[(\d+)\](.*)$", {0:"id",1:"upgrade",2:"cost"}, value)
    return re.sub(r"\[\d+\]", "[]", value)


def depths(rows):
    return dict(n=len(rows), steps_min=min(rows), steps_median=median(rows), steps_max=max(rows))


def role_rows(job):
    args, root, role, dlls = job
    rows = []
    for path in sorted((root / role).glob("[0-9][0-9][0-9][0-9][0-9][0-9]/receipt.json")):
        i = int(path.parent.name)
        if not args.begin <= i < args.end: continue
        receipt = json.loads(path.read_bytes())
        report_path = path.with_name("replay.json")
        report = json.loads(report_path.read_bytes())
        trace = path.with_name("projected.jsonl.gz")
        if (receipt["build_sha256"], receipt["panel_sha256"], receipt["character"], receipt["panel_index"], receipt["report_sha256"], receipt["trace_sha256"]) != (
                root.name, root.parent.name, role, i, sha(report_path), report["original_trace_sha256"]):
            raise ValueError(f"Invalid diagnostic identity: {role} {i}")
        if (report["mode"], report["character"], report["panel_index"], report["simulator_assemblies_sha256"]) != (
                "replay", role, i, dlls):
            raise ValueError(f"Replay provenance mismatch: {role} {i}")
        if args.verify and sha(trace) != receipt["trace_sha256"]:
            raise ValueError("Changed derived trace")
        if args.wire and sha(args.wire / role / f"{i:06}.wire.gz") != receipt["wire_sha256"]:
            raise ValueError("Changed original wire")
        first, steps = report["first_difference"], report["matched_original_steps"]
        screen, floor = scope(trace, steps)
        rows.append((steps, first["status"], screen, labelfield(first), floor, first.get("outcome")))
    return role, rows


def summarize(args):
    root = args.results.resolve(strict=True)
    if not 0 <= args.begin < args.end <= 1000 or not 1 <= args.workers <= len(ROLES):
        raise ValueError("Expected a valid range within the 1000-seed panel and 1–6 workers")
    manifest = root.parents[2] / "builds" / root.name / "manifest.json"
    if sha(manifest) != root.name:
        raise ValueError("The build manifest has changed")
    files = json.loads(manifest.read_bytes())["files"]
    dlls = {name: files["probe/" + name] for name in ("PolicyProbe.dll", "Sts2Sim.Core.dll")}
    jobs = [(args, root, role, dlls) for role in ROLES]
    if args.workers == 1:
        verified = list(map(role_rows, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            verified = list(pool.map(role_rows, jobs))
    roles, groups = {}, defaultdict(list)
    for role, rows in verified:
        if not rows: continue
        roles[role] = dict(**depths([row[0] for row in rows]),
                           status=dict(Counter(row[1] for row in rows)),
                           matched_outcomes=dict(Counter(row[5] for row in rows if row[1] == "matched_terminal")))
        for steps, status, screen, field, floor, _ in rows:
            groups[status, screen, field].append((steps, floor))
    count = sum(len(rows) for _, rows in verified)
    if args.expect is not None and args.expect != count:
        raise ValueError(f"Expected {args.expect} verified reports, found {count}")
    out = []
    for (status, screen, field), entries in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        floors = [v for _, v in entries if v is not None]
        out.append(dict(status=status, screen=screen, field_or_action=field, floor_median=median(floors) if floors else None,
                        **depths([v for v, _ in entries])))
    print(json.dumps(dict(panel_sha256=root.parent.name, build_sha256=root.name, verified=count,
                          roles=roles, classes=out), sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="diagnostics/results/PANEL_SHA/BUILD_SHA")
    parser.add_argument("--begin", type=int, default=0)
    parser.add_argument("--end", type=int, default=1000)
    parser.add_argument("--verify", action="store_true", help="Recompute every projected trace SHA")
    parser.add_argument("--wire", type=Path, help="Additionally verify original wire checksums under ROLE/NNNNNN.wire.gz")
    parser.add_argument("--expect", type=int, help="Require exactly this many completed diagnoses")
    parser.add_argument("--workers", type=int, default=1, help="Independently verify 1–6 roles concurrently")
    summarize(parser.parse_args())
