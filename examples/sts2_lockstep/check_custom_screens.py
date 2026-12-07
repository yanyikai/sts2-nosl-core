"""Exercise newly mapped custom menus on completed original wires, with no original-engine replay."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from compare import verified_dispatch
from run_panel import ROLES, load_panel


def select_cases(previous, per_role):
    picked = defaultdict(list)
    for path in sorted(previous.glob("*/*/replay.json")):
        report = json.loads(path.read_bytes())
        finding = report["first_difference"]
        screen = finding.get("screen")
        if finding["status"] != "bridge_coverage":
            continue
        if screen == "shop" and "CustomEvent" in finding.get("reason", ""):
            screen = "fake_merchant"
        if screen not in ("crystal", "bundle", "fake_merchant"):
            continue
        group = picked[(report["character"], screen)]
        if len(group) < per_role:
            group.append(report["panel_index"])
    return [(role, index, screen) for (role,screen), group in picked.items() for index in group]


def replay_case(args):
    base, host, root, out, scripts, role, index, seed, wanted = args
    sys.path.insert(0, str(scripts))
    from shadow import ShadowSession
    from original import read_trace
    prefix = out / f"{role}-{index}"
    trace = prefix.with_suffix(".jsonl.gz")
    src = base / ("src/spire-advisor-1.7.2" if role == "FOOL" else "original/spirenet-2.1")
    reader = src / ("server" if role == "FOOL" else "py")
    vocabulary = src / ("vocab/vocab.json" if role == "FOOL" else "host/vocab/vocab.json")
    subprocess.run([sys.executable, scripts/"reproject.py", "--reader", reader, "--vocab", vocabulary,
                    "--wire", root/f"wire/{role}/{index:06d}.wire.gz", "--out", trace],check=True)
    stream = iter(read_trace(trace))
    head = next(stream)
    if (head["character"], head["panel_index"]) != (role, index):
        raise ValueError("Wrong original wire")
    seen = Counter()
    compare = ShadowSession(base/"dotnet/dotnet", host, seed, role, prefix.with_suffix(".json"),
                            panel_index=index, mode="replay")
    with compare:
        for r in stream:
            f = r["frame"]
            if r["type"] == "finish":
                if f["type"] == "terminal":
                    compare.finish(f)
                break
            surface = compare.raw.get("screen", "")
            if f["type"] == "bridge_coverage":
                compare.unsupported(f.get("screen"), f.get("reason"))
                break
            if not compare.before_action(f, r["chosen"]):
                break
            label = {"LockstepCrystal":"crystal","LockstepFakeMerchant":"fake_merchant","LockstepBundle":"bundle"}.get(surface)
            if label == wanted:
                seen["matched_decisions"] += 1
                if label == "crystal":
                    seen[r["chosen"][-1]] += 1
                    if len(f["public"]["crystal"]["cells"]) != 121:
                        raise ValueError("Incomplete crystal board")
    return wanted, dict(seen), compare.first["status"], compare.ordinal


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--panel-sha", required=True)
    p.add_argument("--previous-build", required=True)
    p.add_argument("--host", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-role", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    base = args.base.resolve(strict=True)
    panel = load_panel(base/"panel/formal.txt",args.panel_sha)
    root = base/"formal"/args.panel_sha
    previous = base/"diagnostics/results"/args.panel_sha/args.previous_build
    args.out.mkdir(exist_ok=False,parents=True)
    registered = {r: verified_dispatch(sorted((root/"shards"/r).glob("*/result/dispatched.jsonl")),panel,r) for r in ROLES}
    cases = select_cases(previous, args.per_role)
    if not cases or any(i not in registered[r] for r,i,_ in cases):
        raise ValueError("Missing registered cases")
    jobs = [(base,args.host.resolve(strict=True),root,args.out,Path(__file__).resolve().parent,r,i,panel[i],s) for r,i,s in cases]
    stats = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for label, seen, first, steps in pool.map(replay_case,jobs):
            stats[label].update(seen)
            stats[label]["episodes"] += 1
            stats[label]["entered_and_matched"] += int(bool(seen))
            stats[label]["terminal_matches"] += int(first == "matched_terminal")
    print(json.dumps(stats,sort_keys=True))
