"""Replay the frozen live evaluator on the original holdout sample, without fitting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from fit_live_v2 import _sample, _stream
from live_estimate import MODEL, evaluate, evaluate_extras, load_bundle, phase, signature

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(data):
    audit = json.loads((ROOT / "tests/live_eval.json").read_text("utf8"))
    if digest(MODEL) != audit["sha256"]:
        raise ValueError("Frozen model changed")
    bundle = load_bundle()
    rng = np.random.default_rng(12)
    stats = {key: Counter() for key in ("opening", "ongoing")}
    for split in ("formal", "holdout"):
        path = data / (split + "02.jsonl.gz")
        if digest(path) != audit["input_sha256"][path.name]:
            raise ValueError(f"Evaluation input changed: {path.name}")
        for battle in _stream(path, split):
            for s in _sample(battle, rng):
                # Both inputs share the original generator. Formal advances it only.
                if split == "formal":
                    continue
                c = stats[phase(s)]
                c["sampled"] += 1
                n = bundle["support"].get(signature(s), {})
                if (n.get("total", 0) < bundle["min_support"] or not n.get(s["character"])
                        or None in (s["enemy_hp"], s["enemy_max_hp"])):
                    continue
                c["shown"] += 1
                _, _, probability = evaluate(bundle, s)
                count, q = evaluate_extras(bundle, s, probability)
                if q > s["hp"] - 1:
                    raise ValueError("Survivor loss can imply death")
                if not battle["death"] and battle["post_hp"] is not None:
                    c["survivors"] += 1
                    c["covered"] += int(s["hp"] - battle["post_hp"] <= q)
                if count is not None:
                    if not probability <= count <= s["potions"] * probability:
                        raise ValueError("Inconsistent belt predictions")
                    c["one_potion"] += int(s["potions"] == 1)
                    if battle["endpoint"] == "reward" and battle["post_potions"] is not None:
                        c["belt_n"] += 1
                        c["belt_abs_error"] += abs(count - max(0, s["potions"] - battle["post_potions"]))
    for name, c in stats.items():
        old = audit["holdout"][name]["all"]
        if (c["sampled"], c["shown"]) != (old["total"], old["covered"]):
            raise ValueError(f"Unexpected sample coverage for {name}")
        c["belt_mae"] = round(c.pop("belt_abs_error") / c["belt_n"], 6)
    return {"sha256": audit["sha256"], "input_sha256": audit["input_sha256"], "holdout": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory with formal02 and holdout02 jsonl.gz")
    args = parser.parse_args()
    print(json.dumps(check(args.data), indent=2))
