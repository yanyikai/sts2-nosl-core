"""Compare AlphaDefect and SpireNet once both have recorded an entire seed panel."""

import argparse
from collections import Counter
from contextlib import closing
import csv
from hashlib import sha256
import json
from math import comb, sqrt
from pathlib import Path
import sqlite3
from statistics import NormalDist


def index_results(rows, seeds):
    results = {}
    for seed, position, status in rows:
        if not 0 <= position < len(seeds) or seed != seeds[position] or seed in results:
            raise ValueError("Unexpected, misplaced, or duplicated seed in evaluation output")
        results[seed] = status
    if len(results) != len(seeds):
        raise ValueError(f"Only {len(results)}/{len(seeds)} seeds recorded")
    return results


def describe(results):
    counts = Counter(results.values())
    n = len(results)
    p = counts["win"] / n
    z = NormalDist().inv_cdf(0.975)
    denominator = 1 + z*z/n
    middle = (p + z*z/(2*n)) / denominator
    radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return {
        "started": n, "outcomes": dict(sorted(counts.items())),
        "win_rate": p, "wilson_95": [max(0, middle-radius), min(1, middle+radius)],
    }


def read_panel(data):
    seeds = data.decode("utf-8-sig").splitlines()
    if not seeds or len(set(seeds)) != len(seeds) or any(not seed for seed in seeds):
        raise ValueError("The panel must contain distinct nonempty seeds")
    return seeds


def read_pair(seeds, alpha_path, spire_path, character=None):
    with closing(sqlite3.connect(alpha_path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        if character is not None:
            config = json.loads(db.execute("SELECT body FROM config WHERE id=1").fetchone()[0])
            if (config["character"], config["ascension"]) != (character, 10):
                raise ValueError(f"Unexpected AlphaDefect character or ascension in {alpha_path}")
        alpha = index_results(db.execute("SELECT seed,pos,status FROM results"), seeds)
    if "started" in alpha.values():
        raise ValueError("AlphaDefect still has unfinished attempts. Account for interruptions before comparing.")
    def spire_rows(stream):
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if character is not None and (row["lineup"], row["ascension"]) != (character, 10):
                    raise ValueError(f"Unexpected SpireNet character or ascension in {spire_path}")
                yield row["seed"], int(row["seed_id"]), row["result"]

    with spire_path.open(encoding="utf-8-sig") as stream:
        spire = index_results(spire_rows(stream), seeds)
    return alpha, spire


def paired_statistics(alpha, spire):
    pairs = Counter((alpha[s] == "win", spire[s] == "win") for s in alpha)
    alpha_only, spire_only = pairs[True, False], pairs[False, True]
    n_discordant = alpha_only + spire_only
    tail = sum(comb(n_discordant, i) for i in range(min(alpha_only, spire_only) + 1))
    # A paired difference is +1 for SpireNet alone, -1 for AlphaDefect alone, or 0.
    n = len(alpha)
    difference = (spire_only - alpha_only) / n
    difference_ci = None
    if n > 1:
        se = sqrt(max(0.0, n_discordant/n - difference**2) / (n - 1))
        radius = NormalDist().inv_cdf(0.975) * se
        difference_ci = [100*max(-1.0, difference-radius), 100*min(1.0, difference+radius)]
    return {
        "alpha": describe(alpha), "spire": describe(spire),
        "both_win": pairs[True, True], "alpha_only": alpha_only, "spire_only": spire_only,
        "neither_win": pairs[False, False],
        "spire_minus_alpha_percentage_points": 100*difference,
        "paired_normal_95_percentage_points": difference_ci,
        "mcnemar_exact_two_sided_p": min(1., 2*tail / 2**n_discordant),
    }


def compare(panel_path, alpha_path, spire_path, paired_csv=None):
    data = panel_path.read_bytes()
    seeds = read_panel(data)
    alpha, spire = read_pair(seeds, alpha_path, spire_path)
    result = {"seed_file_sha256": sha256(data).hexdigest(), **paired_statistics(alpha, spire)}
    if paired_csv is not None:
        with paired_csv.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["panel_index", "alphadefect", "spirenet"])
            writer.writerows((i, alpha[s], spire[s]) for i, s in enumerate(seeds))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=Path, help="Private seed file, one line per game")
    parser.add_argument("alpha", type=Path, help="AlphaDefect evaluation SQLite database")
    parser.add_argument("spire", type=Path, help="SpireNet evaluation .episodes.jsonl")
    parser.add_argument("--paired-csv", type=Path, help="Write a new public table with outcomes and no seeds")
    options = parser.parse_args()
    print(json.dumps(compare(options.seeds, options.alpha, options.spire, options.paired_csv), indent=2))
