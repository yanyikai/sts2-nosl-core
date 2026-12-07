"""Summarize completed shadow reports by semantic first difference, without printing game inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


def category(finding):
    status = finding["status"]
    if status == "screen_difference":
        return f"screen.{finding['original']}->{finding['simulator']}"
    if status == "candidate_difference":
        def verbs(side):
            return "+".join(sorted({action[0] for action,count in finding[side]})) or "none"
        return f"candidates.original={verbs('original_only')},sim={verbs('simulator_only')}"
    if status == "public_difference":
        path = finding["first_field"]["path"]
        enemy = re.match(r"^public\.enemies\[\d+\]\[(\d+)\](.*)",path)
        if enemy:
            component = ("id", "hp", "max_hp", "block", "intents", "powers")[int(enemy[1])]
            return "public.enemies." + component
        field = re.split(r"[.\[]", path.removeprefix("public."), maxsplit=1)[0]
        return "public." + field
    if status == "bridge_coverage":
        # Ignore variable action labels, native indices and any payload after a colon.
        reason = finding.get("reason", "").partition(":")[0]
        return f"bridge.{finding.get('screen', 'unknown')}.{re.sub(r'[0-9]+', 'N', reason)}"
    return status


def summarize(root, pattern):
    counts, per_role = Counter(), Counter()
    steps = 0
    for path in root.glob(pattern):
        row = json.loads(path.read_bytes())
        name = category(row["first_difference"])
        counts[name] += 1
        per_role[row["character"]] += 1
        steps += row["matched_original_steps"]
    return {"reports":sum(counts.values()),"matched_original_steps":steps,"by_role":dict(per_role),
            "first_difference_categories":dict(counts.most_common())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="The live traces folder or a single frozen diagnostic result folder")
    p.add_argument("--live", action="store_true", help="Use live *.shadow.json reports")
    args = p.parse_args()
    print(json.dumps(summarize(args.folder, "*/*.shadow.json" if args.live else "*/*/replay.json"),indent=2))
