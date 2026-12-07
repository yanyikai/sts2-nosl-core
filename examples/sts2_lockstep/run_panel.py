"""Run a contiguous part of the frozen six-character experiment on Inspire Linux."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROLES = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
FLAGS = {role: {"SILENT": 795, "DEFECT": 6939, "FOOL": 134216475}.get(role, 15131) for role in ROLES}

def load_panel(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Panel checksum changed")
    seeds = data.decode("ascii").splitlines()
    if len(seeds) != 1000 or len(set(seeds)) != 1000 or not all(
        re.fullmatch(r"[0123456789ABCDEFGHJKLMNPQRSTUVWXYZ]{12}", s) for s in seeds
    ):
        raise ValueError("The formal panel must contain 1,000 distinct canonical seeds")
    return seeds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--panel-sha", required=True)
    p.add_argument("--character", choices=ROLES, required=True)
    p.add_argument("--begin", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--shadow-host", type=Path, help="Frozen PolicyProbe build selected for this panel")
    args = p.parse_args()
    if sys.platform != "linux" or not 0 <= args.begin < args.end <= 1000 or not 1 <= args.envs <= 16 or args.threads < 1:
        p.error("Use Inspire Linux, 0 <= begin < end <= 1000, 1..16 environments and a positive thread count.")
    os.umask(0o077)
    base = args.base.resolve(strict=True)
    panel = load_panel(base / "panel/formal.txt", args.panel_sha)
    source = base / "original/spirenet-2.1"
    advisor = base / "src/spire-advisor-1.7.2"
    weights = base / "weights"
    dotnet = base / "dotnet/dotnet"
    probe = (args.shadow_host or base / "build/tag/PolicyProbe.dll").resolve(strict=True)
    for path in (dotnet, probe):
        path.resolve(strict=True)
    scripts = Path(__file__).resolve().parents[1]
    root = base / "formal" / args.panel_sha
    runs = root / "shards" / args.character
    runs.mkdir(parents=True, exist_ok=True)
    shard = runs / f"{args.begin:04}-{args.end:04}"
    shard.mkdir(exist_ok=False)
    seed_path = shard / "seeds.txt"
    seed_path.write_text("\n".join(panel[args.begin:args.end]) + "\n", encoding="ascii")
    common = ["--seeds", seed_path, "--panel-index-offset", str(args.begin),
              "--out", shard / "result", "--public-traces", root / "traces",
              "--wire-traces", root / "wire", "--timings", "--device", args.device,
              "--shadow-host", probe]
    if args.character == "FOOL":
        command = [sys.executable, scripts / "spire_advisor_fool.py", "--source", base / "fool/spirenet-2.1",
                   "--advisor", advisor, "--weights", weights / "FOOL-s44fr4-h15-v255133-ema.pt",
                   "--dotnet", dotnet, *common]
    else:
        manifest = json.loads((source / "models/manifest.json").read_bytes())
        model = next(row for row in manifest["models"] if row["character"] == args.character)
        command = [sys.executable, scripts / "spire_baseline.py", "--source", source,
                   "--character", args.character, "--weights", weights / model["file"],
                   "--dotnet-root", dotnet.parent, "--shadow-dotnet", dotnet,
                   "--envs", str(min(args.envs, args.end-args.begin)), *common]
    environment = dict(os.environ, DOTNET_ROOT=str(dotnet.parent), DOTNET_PROCESSOR_COUNT=str(max(args.threads,2)),
                       OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
                       MKL_NUM_THREADS=str(args.threads), PYTHONUNBUFFERED="1")
    library_paths = [str(base / "runtime-libs/icu73")]
    if args.device == "cpu":
        torch_lib = base / "venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages/torch/lib"
        library_paths.insert(0, str(torch_lib.resolve(strict=True)))
    if inherited := os.getenv("LD_LIBRARY_PATH"):
        library_paths.append(inherited)
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(library_paths)
    with (shard / "runner.log").open("xb") as log:
        proc = subprocess.run(list(map(str, command)), env=environment, stdout=log, stderr=subprocess.STDOUT)
    (shard / "exit-code.txt").write_text(f"{proc.returncode}\n")
    raise SystemExit(proc.returncode)

if __name__ == "__main__":
    main()
