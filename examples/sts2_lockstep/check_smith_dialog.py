"""Verify campfire Smith or shop removal confirmation with paired private simulator reports."""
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


def check(trace_dir, before, after, room="rest"):
    stats = Counter()
    parent_action = ["rest", "SMITH"] if room == "rest" else ["remove"]
    for path in sorted(before.glob("*/*.json")):
        old = json.loads(path.read_bytes())
        new = json.loads((after / path.relative_to(before)).read_bytes())
        if (old["character"], old["panel_index"], old["simulator_assemblies_sha256"]) != (
            new["character"], new["panel_index"], new["simulator_assemblies_sha256"]
        ):
            raise ValueError("Episode or simulator build changed across the comparison")
        stats["paired"] += 1
        old_diff = old["first_difference"]
        if (old_diff.get("original"), old_diff.get("simulator")) != ("select", room):
            stats["other_unchanged"] += ((old["actions_sha256"], old["first_difference"]["status"]) ==
                                         (new["actions_sha256"], new["first_difference"]["status"]))
            continue
        count, end = old["matched_original_steps"], new["matched_original_steps"]
        if count < 2 or end <= count:
            raise ValueError("A confirmation mismatch remained at or before its original stop")
        stream = iter(read_trace((trace_dir / path.relative_to(before)).with_suffix(".jsonl.gz")))
        header = next(stream)
        if (header["character"],header["panel_index"]) != (old["character"],old["panel_index"]):
            raise ValueError("Wrong original episode")
        digest = sha256()
        previous = []
        for i in range(end):
            row = next(stream)
            action = row["chosen"]
            if i == count:
                if (digest.hexdigest() != old["actions_sha256"] or previous[0] != parent_action
                    or previous[1][0] not in ("select", "select_group")
                    or sorted(a[0] for a in row["frame"]["actions"]) != ["cancel", "confirm"]
                    or action[0] not in ("confirm","cancel")):
                    raise ValueError("The original did not present the expected confirmation")
                stats["confirmations_matched"] += 1
                stats[action[0]] += 1
            previous = (previous + [action])[-2:]
            digest.update((key(action) + "\n").encode())
        if new["actions_sha256"] != digest.hexdigest():
            raise ValueError("Revised simulator prefix differs from the frozen original")
    if not stats["confirmations_matched"]:
        raise ValueError("No original confirmation tested")
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("traces", "before", "after"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--room", choices=["rest", "shop"], default="rest")
    args = p.parse_args()
    print(json.dumps(check(args.traces, args.before, args.after, args.room), sort_keys=True))
