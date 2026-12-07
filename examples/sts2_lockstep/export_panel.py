"""Validate paired outcomes on Inspire and export one anonymous row per original episode."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from panel_status import load_episodes
from run_panel import ROLES, load_panel
from summarize_diagnostics import category


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def original_end(trace, role, index):
    with gzip.open(trace, "rb") as stream:
        header = json.loads(next(stream))
        if (header["type"], header["character"], header["panel_index"]) != ("start", role, index):
            raise ValueError(f"Wrong source episode: {role} {index}")
        count = 0
        for count, last in enumerate(stream, 1):
            pass
    if count < 1:
        raise ValueError(f"No final frame: {role} {index}")
    final = json.loads(last)
    if final["type"] != "finish" or final["seq"] != count - 1:
        raise ValueError(f"Incomplete source episode: {role} {index}")
    return final["frame"], final["seq"]


def compare_result(path, role, index, mode, assemblies):
    report = json.loads(path.read_bytes())
    if (report["character"], report["panel_index"], report["mode"], report["simulator_assemblies_sha256"]) != (
            role, index, mode, assemblies):
        raise ValueError(f"Wrong {mode} report: {role} {index}")
    return report


def audit(args):
    base = args.base.resolve(strict=True)
    panel = load_panel(base / "panel/formal.txt", args.panel_sha)
    root = base / "formal" / args.panel_sha
    live = base / "frozen" / args.live_build
    fixed = base / "diagnostics/builds" / args.replay_build
    for build in (live, fixed):
        if digest(build / "manifest.json") != build.name:
            raise ValueError("Frozen manifest checksum mismatch")
    def assemblies(folder):
        return {name: digest(folder / "probe" / name) for name in ("Sts2Sim.Core.dll", "PolicyProbe.dll")}
    baseline_assemblies, corrected_assemblies = assemblies(live), assemblies(fixed)
    episodes = {role: load_episodes(root, panel, role)[1] for role in ROLES}
    for index in range(args.begin, args.end):
        for role in ROLES:
            tag = f"{index:06}"
            result = episodes[role][index]
            original, steps = original_end(root / "traces" / role / f"{tag}.jsonl.gz", role, index)
            terminal = original.get("public", {})
            if result in ("win", "loss"):
                if original["type"] != "terminal" or terminal["outcome"] != result:
                    raise ValueError(f"Original terminal differs from evaluator: {role} {index}")
            elif original["type"] != "interrupted":
                raise ValueError(f"Unclassified original outcome: {role} {index}")
            timing = json.loads((root / "traces" / role / f"{tag}.timing.json").read_bytes())
            if timing["decisions"] != steps:
                raise ValueError(f"Original step count differs from timer: {role} {index}")
            paired = base / "diagnostics/results" / args.panel_sha / fixed.name / role / tag
            receipt = json.loads((paired / "receipt.json").read_bytes())
            if (receipt["character"], receipt["panel_index"], receipt["panel_sha256"], receipt["build_sha256"],
                receipt["original_decisions"], receipt["original_final_type"], receipt["report_sha256"]) != (
                role, index, args.panel_sha, fixed.name, steps, original["type"], digest(paired / "replay.json")):
                raise ValueError(f"Replay receipt disagrees with the original terminal: {role} {index}")
            original_shadow = compare_result(root/"traces"/role/f"{tag}.shadow.json", role, index, "live", baseline_assemblies)
            replay = compare_result(paired/"replay.json", role, index, "replay", corrected_assemblies)
            if replay["original_trace_sha256"] != receipt["trace_sha256"]:
                raise ValueError(f"Unpaired replay: {role} {index}")
            row = dict(panel_index=index, character=role, result=result, floor=terminal.get("floor"),
                       hp=terminal.get("hp"), original_decisions=steps)
            for label, comparison in (("live", original_shadow), ("replay", replay)):
                first = comparison["first_difference"]
                matched = comparison["matched_original_steps"]
                if not 0 <= matched <= steps:
                    raise ValueError(f"Invalid matched prefix: {role} {index}")
                if first["status"] == "matched_terminal" and (matched != steps or
                        any(first[k] != terminal[k] for k in ("outcome", "hp", "floor"))):
                    raise ValueError(f"Claimed terminal match differs from original: {role} {index}")
                row[f"{label}_matched_decisions"] = matched
                row[f"{label}_status"] = first["status"]
                row[f"{label}_field"] = (first.get("first_field") or {}).get("path", first.get("path", ""))
                row[f"{label}_category"] = ("bridge." + str(first.get("screen") or "unknown")
                    if first["status"] == "bridge_coverage" else category(first))
            yield row


def block(args):
    return list(audit(args))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--panel-sha", required=True)
    parser.add_argument("--live-build", required=True)
    parser.add_argument("--replay-build", required=True)
    parser.add_argument("--begin", type=int, default=0)
    parser.add_argument("--end", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux" or not 0 <= args.begin < args.end <= 1000 or not 1 <= args.workers <= 32:
        parser.error("Use Inspire Linux and a valid half-open index range")
    os.umask(0o077)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "summary.csv"
        width = (args.end - args.begin + args.workers - 1) // args.workers
        intervals = [argparse.Namespace(**(vars(args) | {"begin": i, "end": min(i+width,args.end)}))
                     for i in range(args.begin, args.end, width)]
        with ProcessPoolExecutor(max_workers=len(intervals)) as pool, stage.open("w", newline="", encoding="utf-8") as stream:
            writer = None
            for rows in pool.map(block, intervals):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
        os.link(stage, args.output)
    print(f"{(args.end - args.begin) * len(ROLES)} validated paired episodes; SHA256 {digest(args.output)}")
