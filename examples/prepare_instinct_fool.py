"""Build the v0.114.0 Fool checkpoint loader from Spire Mentor's frozen release."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


def build(args):
    upstream = args.source.resolve(strict=True)
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    # Rust embeds data from the sibling Python package at build time.
    checkout = dest / "source"
    for name in ("sts2-rs", "sts2-pycli", "sts2-wiki"):
        shutil.copytree(upstream / name, checkout / name,
                        ignore=shutil.ignore_patterns("target", "__pycache__", ".venv", "bin", "obj"))
    loader = checkout / "sts2-rs/crates/sts2-advisor/src/instinct_advisor.rs"
    src = loader.read_bytes()
    git_blob = hashlib.sha1(b"blob " + str(len(src)).encode() + b"\0" + src).hexdigest()
    if git_blob != "e27ac31983ec7a109a96bc444272d14f0cc3f544":
        raise ValueError("Expected the Fool loader at commit 7d6d9e97")
    old = b'pub const FOOL_GAME_VERSION: &str = "v0.113.0";'
    versions = b'pub const FOOL_GAME_VERSIONS: [&str; 2] = ["v0.113.0", "v0.114.0"];'
    if src.count(old) != 1 or src.count(versions) != 1:
        raise ValueError("Unexpected Fool version table")
    loader.write_bytes(src.replace(old, b'pub const FOOL_GAME_VERSION: &str = "v0.114.0";')
                          .replace(versions, b'pub const FOOL_GAME_VERSIONS: [&str; 1] = ["v0.114.0"];'))
    importer = checkout / "sts2-rs/crates/sts2-workbench/src/state_import.rs"
    roster = importer.read_bytes()
    end = b'    ("REGENT", "Regent"),\n];'
    if roster.count(end) != 1:
        raise ValueError("Unexpected seedless state importer character table")
    importer.write_bytes(roster.replace(end, b'    ("REGENT", "Regent"),\n    ("FOOL", "Fool"),\n];'))
    target = args.target.resolve()
    env = dict(os.environ, RUSTFLAGS="-C target-cpu=native", CARGO_PROFILE_RELEASE_LTO="false",
               CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16", CARGO_PROFILE_RELEASE_DEBUG="0",
               CARGO_TARGET_DIR=str(target), PYO3_PYTHON=str(args.python.resolve(strict=True)),
               RUSTUP_TOOLCHAIN="1.99.1-x86_64-pc-windows-gnu")
    cargo = shutil.which("cargo", path=env["PATH"])
    if not cargo:
        raise ValueError("The Rust 1.99.1 Windows GNU toolchain must be on PATH")
    subprocess.run([cargo, "build", "--offline", "--release", "--locked", "-p", "sts2-py",
                    "--features", "pyo3/extension-module,pyo3/generate-import-lib",
                    "-j", str(args.jobs)], cwd=checkout / "sts2-rs", env=env, check=True)
    binary = dest / "sts2_rs.pyd"
    shutil.copy2(target / "release/sts2_rs.dll", binary)
    print(binary, hashlib.sha256(binary.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dest", "python", "target"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--jobs", default=4, type=int)
    build(parser.parse_args())
