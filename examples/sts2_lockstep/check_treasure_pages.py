"""Check the same original open-chest action before and after adding the optional treasure pages."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .original import read_trace
    from .protocol import key
else:
    from original import read_trace
    from protocol import key


def verify(trace, before, after):
    old, new = [json.loads(p.read_bytes()) for p in (before, after)]
    stream = iter(read_trace(trace))
    header = next(stream)
    identity = (header["character"], header["panel_index"])
    for report in (old, new):
        if (report["character"], report["panel_index"]) != identity:
            raise ValueError("Mismatched reference episode")
    start, end = old["matched_original_steps"], new["matched_original_steps"]
    if end <= start or old["first_difference"]["status"] not in ("candidate_difference", "public_difference"):
        raise ValueError("Expected an original chest divergence and a longer strict new prefix")
    digest = sha256()
    chest_actions = []
    for i in range(end):
        record = next(stream)
        if record["type"] != "step" or record["seq"] != i:
            raise ValueError("Incomplete original decision stream")
        frame, action = record["frame"], record["chosen"]
        if i == start:
            if (digest.hexdigest() != old["actions_sha256"] or frame.get("screen") != "treasure"
                    or ["open_chest"] not in frame["actions"]):
                raise ValueError("The frozen prefix does not reach the same unopened chest")
        if start <= i and frame.get("screen") == "treasure":
            chest_actions.append(action[0])
        digest.update((key(action) + "\n").encode())
    if digest.hexdigest() != new["actions_sha256"]:
        raise ValueError("New simulator prefix differs from the frozen original choices")
    if "open_chest" not in chest_actions or not ({"treasure", "skip", "leave"} & set(chest_actions)):
        raise ValueError("The new prefix must open the real chest and match a subsequent chest decision")
    return {"before_steps": start, "after_steps": end, "matched_treasure_actions": len(chest_actions)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "before", "after"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.trace, args.before, args.after)))
