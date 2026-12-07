"""Replay an existing private original trace against sts2-sim without starting the original game."""

import argparse
import json
from pathlib import Path

if __package__:
    from .shadow import ShadowSession
else:
    from shadow import ShadowSession


def replay_one(trace, seed, panel_index, character, dotnet, host, report, *, reference_sha256=None):
    if __package__:
        from .original import read_trace
    else:
        from original import read_trace
    records = iter(read_trace(trace))
    header = next(records)
    if (header.get("type"), header.get("schema"), header.get("panel_index"), header.get("character","").upper()) != (
            "start", 1, panel_index, character.upper()):
        raise ValueError("Trace belongs to another character, index or schema")
    with ShadowSession(dotnet, host, seed, character, report, panel_index=panel_index, mode="replay",
                       reference_sha256=reference_sha256) as session:
        for record in records:
            frame = record["frame"]
            if record["type"] == "step":
                if frame["type"] == "bridge_coverage":
                    session.unsupported(frame.get("screen"), frame.get("reason", "Unmapped original frame"))
                    break
                if not session.before_action(frame, record["chosen"]):
                    break
            elif record["type"] == "finish":
                if frame["type"] == "terminal":
                    session.finish(frame)
                else:
                    session.close()
                break
            else:
                raise ValueError("Unknown original trace record")


def verified_dispatch(ledgers, seeds, character):
    indices = set()
    for path in ledgers:
        with path.open(encoding="utf-8") as ledger:
            for line in ledger:
                row = json.loads(line)
                if row.get("character", "").upper() != character.upper():
                    continue
                index = row.get("panel_index")
                if (type(index) is not int or not 0 <= index < len(seeds) or index in indices
                        or row.get("ascension") != 10 or row.get("seed") != seeds[index]):
                    raise ValueError("Original dispatch ledger has a duplicate or disagrees with the private panel/A10")
                indices.add(index)
    return indices


def replay(args):
    seeds = args.panel.read_text(encoding="utf-8-sig").splitlines()
    if not 0 <= args.panel_index < len(seeds) or len(set(seeds)) != len(seeds) or not all(seeds):
        raise ValueError("Expected a unique, nonempty private panel and a valid index")
    if args.panel_index not in verified_dispatch([args.ledger], seeds, args.character):
        raise ValueError("No original dispatch for this character and index")
    replay_one(args.trace, seeds[args.panel_index], args.panel_index, args.character, args.dotnet, args.host, args.report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "panel", "ledger", "report", "host"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--panel-index", type=int, required=True)
    parser.add_argument("--character", required=True)
    parser.add_argument("--dotnet", default="dotnet")
    replay(parser.parse_args())
