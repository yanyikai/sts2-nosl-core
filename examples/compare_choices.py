"""Compare alternatives at one public decision, using paired offline rollouts."""

import argparse
import csv
from pathlib import Path


def load_rollouts(path):
    outcomes = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["scenario", "choice", "survived_next", "won_run"]:
            raise ValueError("Expected scenario,choice,survived_next,won_run columns")
        for row in reader:
            scenario = row["scenario"]
            choice = row["choice"]
            result = (row["survived_next"], row["won_run"])
            if not scenario or not choice or result not in {("0", "0"), ("1", "0"), ("1", "1")}:
                raise ValueError(f"Invalid result at line {reader.line_num}")
            choices = outcomes.setdefault(scenario, {})
            if choice in choices:
                raise ValueError(f"Duplicate choice {choice!r} in scenario {scenario!r}")
            choices[choice] = tuple(map(int, result))
    all_choices = set().union(*(choices.keys() for choices in outcomes.values()))
    if len(all_choices) < 2 or any(set(choices) != all_choices for choices in outcomes.values()):
        raise ValueError("Each scenario needs the same two or more choices")
    return outcomes, sorted(all_choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    try:
        outcomes, choices = load_rollouts(args.rollouts)
        if args.baseline not in choices:
            raise ValueError(f"Unknown baseline {args.baseline!r}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")

    n = len(outcomes)
    print(f"Paired scenarios: {n}, baseline: {args.baseline}")
    print("choice | survived next | won run | choice-only wins | baseline-only wins | win delta")
    for choice in choices:
        survived = wins = choice_only = baseline_only = 0
        for alternatives in outcomes.values():
            alive, win = alternatives[choice]
            baseline_win = alternatives[args.baseline][1]
            survived += alive
            wins += win
            choice_only += win > baseline_win
            baseline_only += win < baseline_win
        delta = 100 * (choice_only - baseline_only) / n
        print(f"{choice} | {survived}/{n} | {wins}/{n} | {choice_only} | {baseline_only} | {delta:+.1f} pp")


if __name__ == "__main__":
    main()
