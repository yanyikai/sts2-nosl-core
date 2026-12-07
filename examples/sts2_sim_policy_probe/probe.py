"""Drive one live, off-panel iRyougi simulation with a policy module."""

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import time


def character_resources(detail):
    character = detail["character"]
    if character == "DEFECT":
        return {"orbCapacity": detail["orbCapacity"], "orbs": detail["orbs"]}
    if character == "REGENT":
        blades = [card["forgedBaseDamage"] for pile in ("hand", "draw", "discard", "exhaust")
                  for card in detail[pile] or () if card["forgedBaseDamage"] is not None]
        return {"stars": detail["stars"], "forgedBaseDamage": blades}
    if character == "NECROBINDER":
        return {"pets": [ally for ally in detail["allies"] if ally["isPet"]]}
    if character == "FOOL":
        return {"arrows": detail["arrows"]}
    if character == "SILENT":
        return {k: detail[k] for k in ("cardsDiscardedThisTurn", "cardsDrawnThisCombat")}
    return {}


def run(args):
    panel = args.panel
    if panel is None:
        private_panel = Path(__file__).resolve().parents[2] / "runs/baseline-20261203/seeds.txt"
        if private_panel.is_file():
            panel = private_panel
    if panel is not None:
        formal_seeds = set(panel.read_text(encoding="utf-8-sig").splitlines())
        if args.seed in formal_seeds:
            raise ValueError("Use a seed outside the 1,000-seed evaluation panel")
    policy = importlib.import_module(args.policy + "_policy").make_policy(args)
    if args.train_smoke and not hasattr(policy,"train_smoke"):
        raise ValueError(f"{args.policy} does not provide a training smoke test")
    counts = Counter()
    multiple = Counter()
    selected = Counter()
    actions = hashlib.sha256()
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    stderr = args.out / "engine.stderr.txt"
    with stderr.open("x", encoding="utf-8") as log, (args.out/"decisions.jsonl").open("x", encoding="utf-8") as trace:
        with subprocess.Popen([str(args.dotnet.resolve()), str(args.host.resolve()), args.seed, args.character],
                              stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=log,
                              encoding="utf-8", bufsize=1) as process:
            try:
                for line in process.stdout:
                    frame = json.loads(line)
                    if frame["type"] == "terminal":
                        if process.wait(timeout=30) != 0:
                            raise RuntimeError(f"Engine failed after its terminal frame, see {stderr}")
                        with args.weights.open("rb") as stream:
                            weight_hash = hashlib.file_digest(stream, "sha256").hexdigest()
                        stats = dict(terminal=frame, decisions=dict(counts),
                                     multi_candidate_decisions=dict(multiple), chosen_actions=dict(selected),
                                     steps=sum(counts.values()), action_sha256=actions.hexdigest(),
                                     weights_sha256=weight_hash,
                                     seconds=round(time.monotonic()-start,3))
                        if args.train_smoke:
                            stats["train_smoke"] = policy.train_smoke(frame)
                        (args.out/"summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
                        return stats
                    if frame["type"] != "decision" or frame["seq"] != sum(counts.values()):
                        raise ValueError("Unexpected engine frame or sequence")
                    detail = frame["detail"]
                    if detail["character"] != args.character.upper():
                        raise ValueError(f"Unexpected simulator character {detail['character']}")
                    if frame["seq"] == 0:
                        opening = dict(character=detail["character"], ascension=frame["obs"]["ascensionLevel"],
                                       deck=[c["id"] for c in detail["deck"]], relics=frame["obs"]["relics"],
                                       player=frame["obs"]["player"])
                        (args.out / "opening.json").write_text(json.dumps(opening, indent=2), encoding="utf-8")
                    try:
                        slot, diagnostics = policy(frame)
                    except (ValueError, KeyError, NotImplementedError) as error:
                        stopped = dict(seq=frame["seq"], screen=frame["screen"], floor=detail["floor"],
                                       character=detail["character"], reason=str(error))
                        (args.out / "stopped.json").write_text(json.dumps(stopped, indent=2), encoding="utf-8")
                        raise
                    choices = {x["slotIndex"]:x["label"] for x in frame["obs"]["candidates"]}
                    if slot not in choices:
                        raise ValueError(f"Policy returned an illegal slot on {frame['screen']}: {slot}")
                    screen, label = frame["screen"], choices[slot]
                    counts[screen] += 1
                    multiple[screen] += len(choices) > 1
                    selected[label.split(":",1)[0]] += 1
                    command = json.dumps({"seq":frame["seq"],"slot":int(slot)},separators=(",",":")) + "\n"
                    actions.update(command.encode())
                    step = dict(seq=frame["seq"], floor=detail["floor"], screen=screen,
                                slot=slot,label=label,options=len(choices),policy=diagnostics)
                    if screen == "Combat" and args.character.upper() != "IRONCLAD":
                        step["resources"] = character_resources(detail)
                    trace.write(json.dumps(step)+"\n")
                    trace.flush()
                    process.stdin.write(command)
                    process.stdin.flush()
                raise RuntimeError(f"Engine exited without a terminal frame, see {stderr}")
            finally:
                if process.poll() is None:
                    process.kill()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("alpha","spirenet"), required=True)
    for name in ("source","weights","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--character", type=str.capitalize, default="Ironclad",
                        choices=("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-smoke", action="store_true", help="Run the module's in-memory training check after settlement")
    parser.add_argument("--host", type=Path, default=root/"runs/sim-policy-20261203/artifacts/bin/PolicyProbe/release/PolicyProbe.dll")
    parser.add_argument("--dotnet", type=Path, default=root/"runs/engine-deploy/dotnet-win/dotnet.exe")
    parser.add_argument("--panel", type=Path, help="Optional formal seed list to exclude. Defaults to the local private list when present.")
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False))
