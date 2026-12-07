"""Draw one private formal panel and a separate diagnostic panel on Inspire Linux."""
import argparse
import ctypes
from ctypes.util import find_library
from hashlib import sha256
import os
from pathlib import Path
import secrets
import sys

ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"

def write(path, rows):
    with path.open("x", encoding="ascii", newline="\n") as out:
        for row in rows:
            out.write(row + "\n")

def generate(directory):
    if sys.platform != "linux":
        raise RuntimeError("Create the new samples on Inspire Linux.")
    lib = ctypes.CDLL(find_library("xxhash") or "libxxhash.so.0")
    xxh64 = lib.XXH64
    xxh64.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64)
    xxh64.restype = ctypes.c_uint64
    if xxh64(b"", 0, 0) != 0xef46db3751d8e999:
        raise ValueError("System libxxhash failed its known-answer check.")
    os.umask(0o077)
    directory.mkdir(parents=True, exist_ok=True)
    seen = set()
    for label, count in (("formal",1000), ("pilot",96)):
        seeds, fingerprints = [], []
        while len(seeds) < count:
            seed = "".join(secrets.choice(ALPHABET) for _ in range(12))
            identity = xxh64(seed.encode("ascii"), len(seed), 0)
            if identity not in seen:
                seen.add(identity)
                seeds.append(seed)
                fingerprints.append(sha256(identity.to_bytes(8, "big")).hexdigest().upper())
        path = directory / (label + ".txt")
        write(path, seeds)
        write(directory / (label + ".fingerprints"), sorted(fingerprints))
        print(label, count, sha256(path.read_bytes()).hexdigest())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_directory", type=Path)
    generate(parser.parse_args().private_directory)
