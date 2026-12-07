"""Replay the archived Ironclad pilot and drink the reward-screen Blood Potion in the simulator."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .compare import verified_dispatch
    from .original import read_trace
    from .shadow import ShadowSession
else:
    from compare import verified_dispatch
    from original import read_trace
    from shadow import ShadowSession


def verify(args):
    seeds = args.panel.read_text(encoding="utf-8-sig").splitlines()
    if 6 not in verified_dispatch([args.ledger], seeds, "IRONCLAD"):
        raise ValueError("The A10 dispatch for this original pilot is missing.")
    with TemporaryDirectory() as directory:
        with ShadowSession(args.dotnet, args.host, seeds[6], "IRONCLAD", Path(directory)/"result.json",
                           panel_index=6, mode="simulator_branch") as sim:
            for row in read_trace(args.trace):
                if row["type"] == "start":
                    if row["character"] != "IRONCLAD" or row["panel_index"] != 6:
                        raise ValueError("Expected the original Ironclad pilot at index 6.")
                    continue
                if row["type"] != "step":
                    break
                if row["seq"] < 51:
                    if not sim.before_action(row["frame"], row["chosen"]):
                        raise AssertionError(sim.first)
                    continue
                frame = row["frame"]
                take = ["potion", 0, "none", -1]
                if (row["seq"] != 51 or frame["screen"] != "reward_list" or frame["public"]["floor"] != 5
                        or frame["public"]["potions"][0] != "BLOOD_POTION"
                        or take not in frame["actions"] or row["chosen"] != ["claim", "Card", None, -1]):
                    raise AssertionError("Unexpected original reward screen or player choice.")
                view = sim._align(frame)
                if view is None:
                    raise AssertionError(sim.first)
                sim._apply(view, take)
                after = sim._current().frame
                remaining = [a for a in frame["actions"] if a[0] not in ("potion", "discard_potion")]
                if (frame["public"]["hp"] != 71 or frame["public"]["max_hp"] != 80
                        or after["screen"] != "reward_list" or after["public"]["hp"] != 80
                        or after["public"]["potions"][0] is not None or after["actions"] != remaining):
                    raise AssertionError("Drinking the potion did not leave the expected live reward menu.")
                return {"step":51,"original_choice":row["chosen"],"simulator_choice":take,
                        "hp_before":71,"hp_after":80,"remaining":remaining}
    raise ValueError("The original trace ended before the archived potion decision.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dotnet", "host", "panel", "ledger", "trace"):
        parser.add_argument("--" + name, required=True, type=Path)
    print(json.dumps(verify(parser.parse_args())))
