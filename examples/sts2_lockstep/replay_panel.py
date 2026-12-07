"""Replay completed original traces against one simulator build on Linux."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

if __package__:
    from .compare import replay_one, verified_dispatch
    from .run_panel import ROLES, load_panel
else:
    from compare import replay_one, verified_dispatch
    from run_panel import ROLES, load_panel


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True, help="Private experiment root used by run_panel.py")
    p.add_argument("--panel-sha", required=True)
    p.add_argument("--character", choices=ROLES, required=True)
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--end", type=int, default=1000)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--host", type=Path, required=True, help="Tagged or patched PolicyProbe.dll")
    p.add_argument("--trace-root", type=Path, help="Optional reprojected visible traces in CHARACTER/NNNNNN.jsonl.gz")
    p.add_argument("--output", type=Path, required=True, help="Private output separate from original traces")
    args = p.parse_args()
    if sys.platform != "linux" or not 0 <= args.begin < args.end <= 1000 or args.workers < 1:
        p.error("Requires Linux, a valid half-open index range, and at least one worker")
    import fcntl
    os.umask(0o077)
    base = args.base.resolve(strict=True)
    host = args.host.resolve(strict=True)
    panel = load_panel(base / "panel/formal.txt", args.panel_sha)
    root = base / "formal" / args.panel_sha
    role = args.character
    ledgers = sorted((root / "shards" / role).glob("*/result/dispatched.jsonl"))
    started = verified_dispatch(ledgers, panel, role)
    indices = range(args.begin, args.end)
    trace_root = args.trace_root.resolve(strict=True) if args.trace_root else root / "traces"
    trace_dir = trace_root / role
    def trace(index):
        return trace_dir / f"{index:06d}.jsonl.gz"
    if any(i not in started or not trace(i).is_file() for i in indices):
        p.error("The requested range includes a missing dispatch or an unfinished original trace")
    dest = args.output.resolve()
    if (dest == root or dest.is_relative_to(trace_root) or dest.is_relative_to(root / "traces")
            or dest.is_relative_to(root / "shards")):
        p.error("Choose a replay output separate from original traces and dispatch ledgers")
    directory = dest / role
    directory.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    files = ["compare.py", "protocol.py", "sim_frame.py", "shadow.py", "grouped_select.py", "smith_dialog.py",
             "original.py", "run_panel.py", "replay_panel.py"]
    assemblies = {f.name: digest(f) for f in (host, host.with_name("Sts2Sim.Core.dll"))}
    manifest = {"panel_sha256": args.panel_sha, "simulator_assemblies_sha256": assemblies,
                "replay_code_sha256": {name: digest(here / name) for name in files}}
    with (dest / "manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = dest / "manifest.json"
        if path.exists():
            if json.loads(path.read_bytes()) != manifest:
                p.error("Output belongs to another panel, simulator build or comparison code")
        else:
            tmp = dest / "manifest.json.tmp"
            tmp.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(path)

    def run(index):
        path = directory / f"{index:06d}.shadow.json"
        with (directory / f"{index:06d}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            reference = trace(index)
            sha = digest(reference)
            if not path.exists():
                replay_one(reference, panel[index], index, role, base / "dotnet/dotnet", host, path,
                           reference_sha256=sha)
            row = json.loads(path.read_bytes())
            if (row["mode"], row["panel_index"], row["character"], row.get("original_trace_sha256"),
                    row["simulator_assemblies_sha256"]) != ("replay", index, role, sha, assemblies):
                raise ValueError(f"Saved replay does not match its inputs at anonymous index {index}")
            return row["first_difference"]["status"]
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        counts = Counter(workers.map(run, indices))
    print(json.dumps({"character": role, "begin": args.begin, "end": args.end, "statuses": counts}, sort_keys=True))


if __name__ == "__main__":
    main()
