"""Verify locally supplied files, optionally install missing ones without overwriting."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def check(path, expected):
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"需要普通文件 {path}")
    with path.open("rb") as inp:
        if hashlib.file_digest(inp, "sha256").hexdigest() != expected:
            raise SystemExit(f"文件版本不匹配 {path.name}  预期 SHA-256 {expected}")


def main():
    spec = json.loads((ROOT / "deploy/assets.json").read_bytes())
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=sorted(spec))
    ap.add_argument("--from-dir", type=Path, help="Directory containing authorized files by filename")
    ap.add_argument("--install", action="store_true", help="Copy only missing files into ignored locations")
    args = ap.parse_args()
    if args.install and not args.from_dir:
        ap.error("--install requires --from-dir")
    jobs = []
    for name, record in spec[args.group].items():
        if Path(name).name != name:
            ap.error("invalid filename")
        digest = record["sha256"]
        if args.from_dir:
            check(args.from_dir / name, digest)
        for rel in record["targets"]:
            target = ROOT / rel
            if target.name != name or target.resolve() != target or not target.is_relative_to(ROOT):
                ap.error("invalid file location")
            if not args.from_dir or target.exists():
                check(target, digest)
            elif args.install:
                jobs.append((args.from_dir / name, target, digest))
    for source, target, digest in jobs:
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out)
        check(target, digest)
    print(f"{args.group}  已核对 {len(spec[args.group])} 个文件，新增 {len(jobs)} 份本地副本")


if __name__ == "__main__":
    main()
