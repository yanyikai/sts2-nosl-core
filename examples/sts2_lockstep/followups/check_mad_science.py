"""Replay the archived Violence/Vigor examples and two unaffected controls in both simulators."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path

from sts2_lockstep.compare import replay_one, verified_dispatch
from sts2_lockstep.original import read_trace
from sts2_lockstep.protocol import key


CASES = (("NECROBINDER", 576), ("FOOL", 576), ("NECROBINDER", 575), ("FOOL", 575))


def check(args, case, panel):
    role, index = case
    start = index // 25 * 25
    ledger = args.formal / "shards" / role / f"{start:04}-{start + 25:04}/result/dispatched.jsonl"
    if index not in verified_dispatch([ledger], panel, role):
        raise ValueError("Original A10 dispatch missing from the specified panel")
    bundle = args.projections / role / f"{index:06}"
    trace = bundle / "projected.jsonl.gz"
    with trace.open("rb") as infile:
        digest = file_digest(infile, "sha256").hexdigest()
    reports = []
    for label, host in (("control", args.control), ("patch", args.patch)):
        path = args.output / label / role / f"{index:06}.json"
        replay_one(trace, panel[index], index, role, args.dotnet, host, path, reference_sha256=digest)
        reports.append(json.loads(path.read_bytes()))
    baseline, patched = reports
    archived = json.loads((bundle / "replay.json").read_bytes())
    for field in ("actions_sha256", "matched_original_steps", "first_difference"):
        if archived[field] != baseline[field]:
            raise AssertionError(f"Saved 29-fix baseline disagrees with new control at {field}")
    entries = [r for r in read_trace(trace) if r["type"] == "step"]
    before, after = [r["matched_original_steps"] for r in reports]
    for r in reports:
        h = sha256()
        for step in entries[:r["matched_original_steps"]]:
            h.update((key(step["chosen"]) + "\n").encode())
        if h.hexdigest() != r["actions_sha256"]:
            raise AssertionError("Simulator prefix does not equal the archived original actions")
    status = patched["first_difference"]["status"]
    result = {"role": role, "index": index, "control_matched": before,
              "patched_matched": after, "next_status": status}
    if index == 575:
        if before != after or baseline["first_difference"]["status"] != "matched_terminal" or status != "matched_terminal":
            raise AssertionError("Unaffected original terminal no longer matches")
        for step in entries:
            action = step["chosen"]
            if action and action[0] == "play" and step["frame"]["public"]["hand"][action[1]][0] == "MAD_SCIENCE":
                raise AssertionError("The control played Mad Science")
        return result
    if not any(r["chosen"] == ["event", "TINKER_TIME.pages.CHOOSE_RIDER.options.VIOLENCE"] for r in entries[:before]):
        raise AssertionError("The original did not choose Violence")
    prev = entries[before - 1]
    state = prev["frame"]["public"]
    action = prev["chosen"]
    if action[0] != "play" or state["hand"][action[1]][0] != "MAD_SCIENCE" or ["VIGOR_POWER", 8] not in state["player_powers"]:
        raise AssertionError("Expected the original to attack with Mad Science and 8 Vigor")
    enemy = state["enemies"][action[3]]
    hurt = entries[before]["frame"]["public"]["enemies"][action[3]]
    diff = baseline["first_difference"]["first_field"]
    if (diff != {"path": f"public.enemies[{action[3]}][1]", "original": hurt[1], "simulator": hurt[1] + 16}
            or enemy[1] + enemy[3] - hurt[1] - hurt[3] != 60 or after <= before):
        raise AssertionError("The 60 versus 44 damage difference was not recovered")
    result.update(floor=state["floor"], enemy=enemy[0], starting_hp=enemy[1], starting_block=enemy[3],
                  control_hp=diff["simulator"], patched_and_original_hp=hurt[1])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("formal", "panel", "projections", "dotnet", "control", "patch", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.control.read_bytes() != args.patch.read_bytes():
        raise ValueError("The baseline and patched hosts must use the same PolicyProbe.dll")
    seeds = args.panel.read_text(encoding="utf-8-sig").splitlines()
    with ThreadPoolExecutor(max_workers=4) as workers:
        for result in workers.map(lambda case: check(args, case, seeds), CASES):
            print(json.dumps(result), flush=True)
