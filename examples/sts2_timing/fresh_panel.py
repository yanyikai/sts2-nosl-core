"""Register new P/M timing samples on the shared volume using the game's XXH64 seed identity."""
import argparse
import ctypes
from ctypes.util import find_library
import hashlib
import json
import os
from pathlib import Path
import secrets

ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"


def native_identity():
    dll = ctypes.CDLL(find_library("xxhash") or "libxxhash.so.0")
    xxh64 = dll.XXH64
    xxh64.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64)
    xxh64.restype = ctypes.c_uint64
    if xxh64(b"",0,0) != 0xef46db3751d8e999: raise ValueError("Incorrect XXH64 implementation")
    def identity(seed):
        if not 1<=len(seed) or seed.startswith("old"): raise ValueError("Expected a current-version game seed")
        payload=seed.encode("utf-8")
        return xxh64(payload,len(payload),0)
    return identity


def prepare(base, name, count, warmups):
    prefix={"policy":"P","mech":"M"}[name]
    identity=native_identity()
    arena=base/"efficiency-1203"
    directory=arena/name
    directory.mkdir(exist_ok=True,parents=True)
    previous=[base/"panel/formal.txt",base/"panel/pilot.txt",base/"timing-ironclad-24/panel-final/panel.txt",
              base/"timing-ironclad-24/panel-final/warmup.txt"]
    previous.extend(path for path in (base/"timing-ironclad-24").rglob("*.txt")
                    if path.name in ("panel.txt","warmup.txt") and path not in previous)
    other="mech" if name=="policy" else "policy"
    previous.extend(path for path in (arena/other/"warmup.txt", arena/other/"panel.txt") if path.is_file())
    blocked=set()
    inventory={}
    for f in sorted(previous):
        values=f.read_text(encoding="utf-8-sig").splitlines()
        blocked.update(map(identity,values))
        inventory[str(f.relative_to(base))]=[len(values),hashlib.sha256(f.read_bytes()).hexdigest()]
    claims=arena/"timing-identity-claims"
    claims.mkdir(exist_ok=True)
    record=directory/"seed-registry.json"
    if record.exists():
        expected=json.loads(record.read_bytes())["files"]
        for label,n in (("panel",count),("warmup",warmups)):
            path=directory/(label+".txt")
            if (len(path.read_text().splitlines()),hashlib.sha256(path.read_bytes()).hexdigest())!=(n,expected[label]):
                raise ValueError("Existing samples do not match the request or their freeze")
        return
    (directory/"registration.claim").mkdir()
    fresh=[]
    while len(fresh)<count+warmups:
        seed=prefix+"".join(secrets.choice(ALPHABET) for _ in range(11)); ident=identity(seed)
        digest=hashlib.sha256(ident.to_bytes(8,"big")).hexdigest()
        if ident in blocked: continue
        try: (claims/digest).mkdir()
        except FileExistsError: continue
        blocked.add(ident); fresh.append(seed)
    files={}
    for label,entries in (("panel",fresh[:count]),("warmup",fresh[count:])):
        file=directory/(label+".txt")
        with file.open("x",encoding="ascii",newline="\n") as out:
            out.write("\n".join(entries)+"\n");out.flush();os.fsync(out.fileno())
        files[label]=hashlib.sha256(file.read_bytes()).hexdigest()
    with record.open("x") as out:
        json.dump(dict(files=files, game="XXH64/UTF8/0", previous=inventory),out,sort_keys=True)
    print(json.dumps(dict(name=name,formal=count,warmups=warmups,previous_unique=len(blocked)-len(fresh),files=files)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True);p.add_argument("--name",choices=("policy","mech"),required=True)
    p.add_argument("--count",type=int,required=True);p.add_argument("--warmups",type=int,required=True)
    a=p.parse_args();os.umask(0o077)
    if min(a.count,a.warmups)<1: p.error("Positive sample counts required")
    prepare(a.base.resolve(strict=True),a.name,a.count,a.warmups)
