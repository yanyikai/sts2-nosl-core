"""Distribute fixed disjoint CPU shards across Inspire notebooks using the shared private directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys

from run_panel import ROLES, load_panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--panel-sha", required=True)
    parser.add_argument("--roles", nargs="+", choices=ROLES, default=list(ROLES))
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--envs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--shadow-host", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux" or args.workers <= 0 or len(set(args.roles)) != len(args.roles):
        parser.error("Use Inspire Linux, unique roles and a positive worker count")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ["DOTNET_EnableCrashReport"] = "0"
    base = args.base.resolve()
    panel = load_panel(base / "panel/formal.txt", args.panel_sha)
    root = base / "formal" / args.panel_sha / "queue"
    root.mkdir(parents=True, exist_ok=True)
    # One shared partition per character ensures every worker uses the same claim keys.
    size = 25
    jobs = [(role, begin, min(begin+size, len(panel))) for begin in range(0,len(panel),size)
            for role in args.roles]

    def worker(worker_number):
        for role, begin, end in jobs:
            ticket = root / f"{role}-{begin:04}-{end:04}"
            try:
                ticket.mkdir()
            except FileExistsError:
                continue
            (ticket / "owner.json").write_text(json.dumps({"host":socket.gethostname(),"pid":os.getpid(),
                                                          "worker":worker_number})+"\n")
            run = Path(__file__).with_name("run_panel.py")
            with (ticket / "dispatch.log").open("xb") as stream:
                proc = subprocess.run([sys.executable, str(run), "--base", str(base), "--panel-sha", args.panel_sha,
                                       "--character", role, "--begin", str(begin), "--end", str(end),
                                       "--envs", str(args.envs), "--device", "cpu", "--threads", str(args.threads),
                                       "--shadow-host", str(args.shadow_host.resolve(strict=True))],
                                      stdout=stream, stderr=subprocess.STDOUT)
            (ticket / "exit-code.txt").write_text(str(proc.returncode)+"\n")
            if proc.returncode:
                print("Worker stopped at", role, begin, end, "exit",proc.returncode,flush=True)
                return False
        return True

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ok = list(pool.map(worker,range(args.workers)))
    sys.exit(0 if all(ok) else 1)
