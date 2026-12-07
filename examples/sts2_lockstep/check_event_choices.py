"""Compare native event buttons to a frozen original with a fixed simulator core."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .original import read_trace
    from .protocol import key
else:
    from original import read_trace
    from protocol import key


def group(finding):
    field = (finding.get("first_field") or {}).get("path", "")
    if field.startswith("public.event_options"):
        return "event_options"
    return finding["status"]


def check(before, after, traces):
    paired = Counter()
    for source in sorted(before.glob("*/*.json")):
        rel = source.relative_to(before)
        old, new = (json.loads(p.read_bytes()) for p in (source, after / rel))
        for name in ("original_trace_sha256", "character", "panel_index"):
            if old[name] != new[name]:
                raise ValueError("Comparison crossed original episodes")
        if old["simulator_assemblies_sha256"]["Sts2Sim.Core.dll"] != new["simulator_assemblies_sha256"]["Sts2Sim.Core.dll"]:
            raise ValueError("Core changed between native event adapters")
        counts = [r["matched_original_steps"] for r in (old, new)]
        if counts[1] < counts[0]:
            raise ValueError("Strictly matched original prefix shortened")
        hashes = {n: [] for n in counts}
        for row in (old, new):
            hashes[row["matched_original_steps"]].append(row["actions_sha256"])
        digest = sha256()
        stream = iter(read_trace((traces / rel).with_suffix(".jsonl.gz")))
        start = next(stream)
        if (start["character"], start["panel_index"]) != (old["character"], old["panel_index"]):
            raise ValueError("Original trace header changed")
        for i in range(max(counts) + 1):
            if any(h != digest.hexdigest() for h in hashes.get(i, ())):
                raise ValueError("An accepted action prefix differs from the original")
            if i < max(counts):
                action = next(stream)["chosen"]
                digest.update((key(action) + "\n").encode())
        category = group(old["first_difference"])
        result = "advanced" if counts[1] > counts[0] else "same_depth"
        paired[category + "/" + result] += 1
    if not paired:
        raise ValueError("Missing paired reports")
    return paired


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "traces"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.before, args.after, args.traces), sort_keys=True))
