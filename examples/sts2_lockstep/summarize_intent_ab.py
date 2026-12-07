"""Recompute the visible-intent and Sloth counts from private paired simulator reports."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re


ROLES = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")


def report(path, role, index):
    r = json.loads(path.read_bytes())
    if (r["character"], r["panel_index"]) != (role, index):
        raise ValueError(f"Report identity mismatch in {path}")
    return r["matched_original_steps"], r["first_difference"]


def public_at(trace, step):
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["type"] == "step" and row["seq"] == step:
                return row["frame"]["public"]
    raise ValueError(f"Missing step {step} in {trace}")


def summarize(args):
    intents, sloth, enemies, sloth_roles = Counter(), Counter(), Counter(), Counter()
    controls = 0
    for role in ROLES:
        for index in range(args.count):
            original = args.control / role / f"{index:06}"
            trace = original / "projected.jsonl.gz"
            old_step, old = report(original / "replay.json", role, index)
            result = args.intents / role / f"{index:06}.json"
            old_field = old.get("first_field") or {}
            match = re.fullmatch(r"public.enemies\[(\d+)\]\[4\]\.length", old_field.get("path", ""))
            if not match:
                if old["status"] == "matched_terminal" and result.is_file():
                    step, control = report(result, role, index)
                    if (step, control["status"]) != (old_step, "matched_terminal"):
                        raise ValueError(f"Previously matching control regressed at {role} {index}")
                    controls += 1
                continue
            enemy = public_at(trace, old_step)["enemies"][int(match[1])]
            if len(enemy[4]) != old_field["original"]:
                raise ValueError("Recorded intent count does not match the frozen observation")
            enemies[enemy[0]] += 1
            new_step, new = report(result, role, index)
            if new_step <= old_step:
                raise ValueError(f"Intent correction did not advance {role} {index}")
            intents[new["status"]] += 1
            field = new.get("first_field") or {}
            power = re.fullmatch(r"public.player_powers\[(\d+)\]\[1\]", field.get("path", ""))
            if not power:
                continue
            name, amount = public_at(trace, new_step)["player_powers"][int(power[1])]
            if name != "SLOTH_POWER":
                continue
            if amount != field["original"]:
                raise ValueError("Recorded Sloth amount does not match the frozen observation")
            final_step, final = report(args.sloth / role / f"{index:06}.json", role, index)
            if final_step <= new_step:
                raise ValueError(f"Sloth correction did not advance {role} {index}")
            sloth_roles[role] += 1
            sloth[final["status"]] += 1
    return {"panel": len(ROLES) * args.count, "matched_controls": controls,
            "intent_enemies": enemies, "after_intents": intents,
            "sloth_roles": sloth_roles, "after_sloth": sloth}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "intents", "sloth"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--count", type=int, default=120, help="Indices per role, starting at zero.")
    print(json.dumps(summarize(parser.parse_args()), sort_keys=True))
