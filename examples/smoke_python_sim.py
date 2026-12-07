"""Exercise the pinned Python rules engine without Gymnasium or game files."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="root of yizhang-dream/sts2-simulator")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    for required in ("sts2_env/run/run_manager.py", "docs/CARDS_REFERENCE.md"):
        if not (checkout / required).is_file():
            parser.error(f"Missing {required} in {checkout}")
    sys.path.insert(0, str(checkout))
    # The core registers event and power implementations when imported.
    import sts2_env.events
    import sts2_env.powers
    from sts2_env.run.run_manager import RunManager

    for seed in args.seeds:
        run = RunManager(seed=seed, character_id="Ironclad", ascension_level=0, start_with_neow=True)
        policy = random.Random(20261202)
        phases = Counter()
        fingerprint = sha256()
        steps = 0
        while not run.is_over:
            if steps == 5000:
                raise RuntimeError(f"seed={seed}: step limit reached in {run.phase}")
            actions = run.get_available_actions()
            if not actions:
                raise RuntimeError(f"seed={seed}: no legal actions in {run.phase}")
            index = policy.randrange(len(actions))
            action = actions[index]
            fingerprint.update(f'{run.phase}:{len(actions)}:{index}:{action["action"]}\n'.encode())
            phases[run.phase] += 1
            run.take_action(action)
            steps += 1
        print(json.dumps({
            "seed": seed, "steps": steps, "floor": run.run_state.total_floor,
            "phase": run.phase, "hp": run.run_state.player.current_hp, "won": run.player_won,
            "decisions_by_phase": phases, "action_trace_sha256": fingerprint.hexdigest(),
        }, sort_keys=True))


if __name__ == "__main__":
    main()
