"""Verify a simulator potion discard on a finished Neow page from a frozen private pilot opening."""
import argparse
import json
from pathlib import Path

from sts2_lockstep.compare import verified_dispatch
from sts2_lockstep.original import read_trace
from sts2_lockstep.protocol import compare, key
from sts2_lockstep.shadow import Engine
from sts2_lockstep.sim_frame import canonical


def check(args):
    seeds = args.panel.read_text(encoding="utf-8-sig").splitlines()
    records = iter(read_trace(args.trace))
    header = next(records)
    role, index = header["character"], header["panel_index"]
    if header["type"] != "start" or index not in verified_dispatch(args.ledger, seeds, role):
        raise ValueError("Trace identity and private A10 dispatch must agree")
    choice, finished = next(records), next(records)
    if choice.get("chosen") != ["event_relic", "PHIAL_HOLSTER"] or finished.get("chosen") != ["leave"]:
        raise ValueError("Requires a frozen opening where Neow grants Phial Holster and the original proceeds")
    engine = Engine(args.dotnet, args.host, seeds[index], role, 90)
    try:
        frame = canonical(engine.next())

        def take(view, action):
            slots = view.bindings.get(key(action), [])
            if len(slots) != 1:
                raise ValueError(f"Expected one executable slot for {action}")
            return canonical(engine.step(slots[0]))

        if compare(choice["frame"], frame.frame):
            raise ValueError("Opening does not match the frozen original")
        frame = take(frame, choice["chosen"])
        if compare(finished["frame"], frame.frame):
            raise ValueError("Finished event page does not match the frozen original")
        before = frame.frame["public"]
        belt = before["potions"].copy()
        if not 0 <= args.slot < len(belt) or belt[args.slot] is None:
            raise ValueError("Expected an occupied physical slot")
        potion = belt[args.slot]
        belt[args.slot] = None
        updated = take(frame, ["discard_potion", args.slot])
        if updated.frame["screen"] != "event" or updated.frame["public"] != dict(before, potions=belt):
            raise ValueError("Discard should empty only the selected slot and keep the event open")
        if ["discard_potion", args.slot] in updated.frame["actions"]:
            raise ValueError("The emptied slot is still selectable")
        leave = take(updated, ["leave"])
        if leave.frame["screen"] != "map" or leave.frame["public"]["potions"] != belt:
            raise ValueError("Expected the map to open with the updated belt")
        print(json.dumps({"event": before["event"], "discarded": potion, "slot": args.slot,
                          "next_screen": leave.frame["screen"], "verified": True}))
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("panel", "trace", "host", "dotnet"):
        parser.add_argument("--" + n, type=Path, required=True)
    parser.add_argument("--ledger", nargs="+", type=Path, required=True)
    parser.add_argument("--slot", type=int, default=0)
    check(parser.parse_args())
