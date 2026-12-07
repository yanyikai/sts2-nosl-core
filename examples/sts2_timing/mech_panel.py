"""Freeze and cross-check the independent engine timing panel without exporting seed strings."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re

ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
MASK = (1 << 64) - 1
P1, P2, P3, P4, P5 = (11400714785074694791, 14029467366897019727, 1609587929392839161,
                     9650029242287828579, 2870177450012600261)


def rotate(x, n):
    return ((x << n) | (x >> (64-n))) & MASK


def fingerprint(seed):
    """XXH64 for the canonical 12 ASCII bytes, as used by v0.114.0's RunRngSet."""
    if not re.fullmatch(f"[{ALPHABET}]{{12}}", seed):
        raise ValueError("Not a canonical seed")
    b = seed.encode("ascii")
    k = rotate(int.from_bytes(b[:8], "little") * P2 & MASK, 31) * P1 & MASK
    h = (rotate((P5 + 12) ^ k, 27) * P1 + P4) & MASK
    h = (rotate(h ^ (int.from_bytes(b[8:], "little") * P1 & MASK), 23) * P2 + P3) & MASK
    h = ((h ^ (h >> 33)) * P2) & MASK
    h = ((h ^ (h >> 29)) * P3) & MASK
    return sha256((h ^ (h >> 32)).to_bytes(8, "big")).hexdigest()


def load(path):
    seeds = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        seed = json.loads(line).get("seed") if path.suffix == ".jsonl" else line.strip()
        if seed and re.fullmatch(f"[{ALPHABET}]{{12}}", seed):
            seeds.append(seed)
    return seeds


def verify(out, peer, extra):
    sets = [set(map(fingerprint, load(d/f"{name}.txt"))) for d in (out, peer) for name in ("panel","warmup")]
    if list(map(len, sets[:2])) != [18,6] or not all(sets[2:]) or sum(map(len, sets)) != len(set.union(*sets)):
        raise ValueError("Timing panel counts or RNG separation failed")
    if set.union(*sets[:2]) & set(extra.read_text().splitlines()):
        raise ValueError("New M seeds collide with an archived local experiment")
    return [len(s) for s in sets]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("verify", "export"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--peer", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--inputs", type=Path, nargs="+")
    args = p.parse_args()
    os.umask(0o077)
    if args.operation == "verify":
        print(verify(args.out, args.peer, args.extra))
    else:
        with args.out.open("x") as f:
            rows = {fingerprint(s) for file in args.inputs for s in load(file)}
            f.write("\n".join(sorted(rows))+"\n")
        print(len(rows))
