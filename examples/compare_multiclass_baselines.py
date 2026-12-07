"""Compare paired A10 runs on the same 1,000 seeds, optionally including Ironclad."""

import argparse
from collections import Counter
from contextlib import closing
import csv
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import sqlite3
from statistics import NormalDist, mean, stdev

from compare_baselines import paired_statistics, read_pair, read_panel


CHARACTERS = ("SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
ALL_CHARACTERS = ("IRONCLAD", *CHARACTERS)


def read_loss_acts(paths, alpha, spire):
    alpha_path, spire_path = paths
    with closing(sqlite3.connect(alpha_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        left = dict(db.execute("SELECT seed,act FROM results WHERE status='loss'"))
    with spire_path.open(encoding="utf-8-sig") as stream:
        rows = (json.loads(line) for line in stream if line.strip())
        right = {r["seed"]: r["act"] for r in rows if r["result"] == "loss"}
    for acts, outcomes in ((left, alpha), (right, spire)):
        if set(acts) != {s for s, outcome in outcomes.items() if outcome == "loss"}:
            raise ValueError("Death locations do not match final outcomes")
        if any(a not in (0, 1, 2) for a in acts.values()):
            raise ValueError("Expected a zero-based act index on every normal death")
    return ({s: a + 1 for s, a in left.items()}, {s: a + 1 for s, a in right.items()})


def equal_weight_summary(seeds, pairs, characters):
    # Use the seed as the independent unit, retaining correlations between characters.
    def wins_on_seed(seed, side):
        return sum(pairs[role][side][seed] == "win" for role in characters)

    counts = [(wins_on_seed(seed, 0), wins_on_seed(seed, 1)) for seed in seeds]
    differences = [(s - a) / len(characters) for a, s in counts]
    difference = mean(differences)
    radius = NormalDist().inv_cdf(0.975) * stdev(differences) / sqrt(len(seeds))
    return {
        "games_per_model": len(seeds) * len(characters),
        "alpha_wins": sum(a for a, s in counts),
        "spire_wins": sum(s for a, s in counts),
        "spire_minus_alpha_percentage_points": 100 * difference,
        "seed_paired_normal_95_percentage_points": [100 * (difference - radius), 100 * (difference + radius)],
    }


def compare_characters(panel_path, paths, paired_csv=None):
    data = panel_path.read_bytes()
    seeds = read_panel(data)
    characters = ALL_CHARACTERS if "IRONCLAD" in paths else CHARACTERS
    if len(seeds) != 1000 or set(paths) != set(characters):
        raise ValueError("Expected 1,000 seeds and five non-Ironclad role pairs, optionally plus Ironclad")
    pairs = {}
    loss_acts = {}
    per_character = {}
    for character in characters:
        alpha, spire = read_pair(seeds, *paths[character], character=character)
        pairs[character] = (alpha, spire)
        per_character[character] = paired_statistics(alpha, spire)
        loss_acts[character] = read_loss_acts(paths[character], alpha, spire)
        for model, acts in zip(("alpha", "spire"), loss_acts[character]):
            per_character[character][model]["deaths_by_act"] = dict(sorted(Counter(acts.values()).items()))

    if paired_csv:
        with paired_csv.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["panel_index", "character", "alphadefect", "spirenet",
                             "alphadefect_death_act", "spirenet_death_act"])
            for i, seed in enumerate(seeds):
                for character, (alpha, spire) in pairs.items():
                    left, right = loss_acts[character]
                    writer.writerow((i, character, alpha[seed], spire[seed], left.get(seed), right.get(seed)))
    result = {
        "seed_file_sha256": sha256(data).hexdigest(),
        "per_character": per_character,
        "five_role_equal_weight": equal_weight_summary(seeds, pairs, CHARACTERS),
    }
    if "IRONCLAD" in paths:
        result["six_role_equal_weight"] = equal_weight_summary(seeds, pairs, ALL_CHARACTERS)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=Path, help="Same private seed panel as the Ironclad baseline")
    parser.add_argument("--role", nargs=3, action="append", required=True,
                        metavar=("CHARACTER", "ALPHA_SQLITE", "SPIRE_EPISODES"))
    parser.add_argument("--paired-csv", type=Path, help="Create an anonymous public table, one row per seed and role")
    args = parser.parse_args()
    paths = {}
    for character, alpha, spire in args.role:
        if character in paths:
            parser.error(f"Duplicate role: {character}")
        paths[character] = (Path(alpha), Path(spire))
    print(json.dumps(compare_characters(args.seeds, paths, args.paired_csv), indent=2))
