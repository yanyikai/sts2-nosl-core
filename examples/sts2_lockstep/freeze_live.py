"""Freeze the Python comparator and published simulator together before dispatch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from run_panel import load_panel


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--panel-sha", required=True)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Freeze the actual Linux deployment")
    os.umask(0o077)
    base = args.base.resolve(strict=True)
    examples = Path(__file__).resolve().parents[1]
    probe = args.probe.resolve(strict=True)
    load_panel(base / "panel/formal.txt", args.panel_sha)
    files = {Path("examples") / name:examples / name for name in
             ("spire_baseline.py","spire_baseline_host.py","spire_advisor_fool.py","prepare_spire_advisor_fool.py")}
    files.update({Path("examples/sts2_lockstep") / path.name:path for path in
                  (examples / "sts2_lockstep").glob("*.py")})
    for name in ("PolicyProbe.dll","PolicyProbe.deps.json","PolicyProbe.runtimeconfig.json",
                 "Sts2Sim.Core.dll","System.IO.Hashing.dll"):
        files[Path("probe") / name] = probe.parent / name
    inputs = {str(name):digest(src) for name,src in sorted(files.items())}
    for sub in ("original","fool"):
        host = base / sub / "spirenet-2.1/host/out/bin/SpireHost/release"
        for dll in sorted(host.glob("SpireHost*.dll")):
            inputs[f"{sub}/{dll.name}"] = digest(dll)
        inputs[f"{sub}/profile"] = digest(base / sub / "veteran-profile.json")
    for pt in sorted((base / "weights").glob("*.pt")):
        inputs[f"weights/{pt.name}"] = digest(pt)
    inputs["game/sts2.dll"] = digest(base / "game/sts2.dll")
    inputs["panel/formal.txt"] = args.panel_sha
    config = json.dumps(inputs,sort_keys=True,indent=2).encode("ascii") + b"\n"
    key = hashlib.sha256(config).hexdigest()
    store = base / "frozen"
    store.mkdir(exist_ok=True)
    target = store / key
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=store) as temp:
            stage = Path(temp) / "snapshot"
            for name,src in files.items():
                out = stage / name
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, out)
                if digest(out) != inputs[str(name)]:
                    raise RuntimeError(f"Source changed during snapshot: {name}")
            (stage / "manifest.json").write_bytes(config)
            stage.rename(target)
    if (target / "manifest.json").read_bytes() != config:
        raise ValueError("Frozen comparison manifest does not match its name")
    print(key)
