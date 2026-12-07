"""Check that two Linux simulator builds give the same first genuine choice for six characters."""
import argparse
import json
from pathlib import Path
import sys

if __package__:
    from .protocol import compare, key
    from .shadow import Engine
    from .sim_frame import canonical
else:
    from protocol import compare, key
    from shadow import Engine
    from sim_frame import canonical


def first_choice(dotnet, host, seed, role):
    engine = Engine(dotnet, host, seed, role, timeout=45)
    try:
        view = canonical(engine.next())
        for forced in range(8):
            actions = view.frame["actions"]
            if len(actions) > 1:
                return forced, view.frame
            slots = view.bindings[key(actions[0])]
            if len(slots) != 1:
                raise RuntimeError("Unbound or ambiguous forced choice during startup")
            view = canonical(engine.step(slots[0]))
        raise RuntimeError("No player choice after eight forced startup decisions")
    finally:
        engine.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dotnet", type=Path, required=True)
    p.add_argument("--host", type=Path, required=True)
    p.add_argument("--other-host", type=Path, required=True)
    p.add_argument("--private-seed-file", type=Path, required=True, help="One locally generated off-panel seed")
    p.add_argument("--exclude-panel", type=Path, required=True)
    args = p.parse_args()
    seeds = args.private_seed_file.read_text().splitlines()
    if (sys.platform != "linux" or len(seeds) != 1 or not seeds[0]
            or seeds[0] in args.exclude_panel.read_text().splitlines()):
        p.error("Requires private Linux execution and one off-panel diagnostic seed")
    for role in ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"]:
        a, b = [first_choice(args.dotnet, host, seeds[0], role) for host in (args.host, args.other_host)]
        difference = compare(a[1], b[1])
        if a[0] != b[0] or difference or a[1]["public"]["character"] != role:
            raise ValueError(f"Startup mismatch for {role}: {difference}")
        print(json.dumps({"character": role, "forced_before_choice": a[0], "screen": a[1]["screen"],
                          "floor": a[1]["public"]["floor"], "actions": len(a[1]["actions"])}), flush=True)
