"""Make a separate copy of the v21 CPU/GPU collector with full arrival inputs.

Run beside the existing research kit, then collect into a fresh --out-dir.
This command only transforms source. It never imports or launches a collector.
"""
from __future__ import annotations

import argparse
from pathlib import Path

_FIELDS = ("total_floor", "max_energy", "combats_won", "elites_won", "bosses_won")
_START = "                        act_snaps[act_idx].append({"
_EXTRA = '''                        from spire.schema import PubRunCol
                        last_elite = ""
                        public_run = f.pub_run
                        col = int(PubRunCol.LAST_ELITE_ENCOUNTER)
                        if public_run is not None and len(public_run) and public_run.shape[1] > col:
                            encounter_id = int(public_run[0, col])
                            if encounter_id > 1:
                                last_elite = vocab.name("encounter", encounter_id)
'''
_ENTRY = '''                            "state_id": f"arrival_{char_name}_{seed_int}_{act_idx}_{len(act_snaps[act_idx])}",
                            "last_elite_encounter": last_elite,
'''


def upgrade_source(source: str) -> str:
    """Fail closed when the v21 collector layout changes or was already upgraded."""
    if source.count(_START) != 1 or '"last_elite_encounter":' in source:
        raise ValueError("Expected one unmodified v21 arrival snapshot block")
    before, after = source.split(_START)
    snapshot, end, _ = after.partition("\n                        })")
    if (not end or 'dag = compute_map_dag_features(f, vocab, S)' not in before
            or 'st_m, deck_cache = extract_state_dict(' not in before
            or '"seed_int": seed_int' not in snapshot or '"state_id":' in snapshot
            or any(f'"{k}":' not in before or f'"{k}":' in snapshot for k in _FIELDS)):
        raise ValueError("Unrecognized arrival feature extraction; review the collector schema")
    fields = "".join(f'                            "{k}": st_m["{k}"],\n' for k in _FIELDS)
    revised = before + _EXTRA + _START + "\n" + _ENTRY + fields + after.lstrip("\n")
    compile(revised, "<arrival-collector>", "exec")
    return revised


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    revised = upgrade_source(args.source.read_text(encoding="utf-8-sig"))
    with args.destination.open("x", encoding="utf-8", newline="\n") as out:
        out.write(revised)
    print(f"Created {args.destination}. Use a fresh --out-dir to avoid reusing incomplete shards.")


if __name__ == "__main__":
    main()
