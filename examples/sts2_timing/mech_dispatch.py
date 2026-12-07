"""Time each role on its own physical core. A recorded original is never relaunched."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from mech_panel import verify


ROLES = ("IRONCLAD","SILENT","DEFECT","REGENT","NECROBINDER","FOOL")


def cores():
    ids = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        p = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        physical = ((p/"physical_package_id").read_text().strip(),(p/"core_id").read_text().strip())
        ids.setdefault(physical,cpu)
    return list(ids.values())


def main():
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--base", type=Path, required=True)
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--phase", choices=("warmup","panel"), required=True)
    args = q.parse_args()
    os.umask(0o077)
    base, work = args.base.resolve(), args.work.resolve()
    verify(work, work.parent/"policy", work.parent/"local-mech-fingerprints.txt")
    cpu = cores()
    if len(cpu)<len(ROLES):
        raise ValueError("Need six distinct visible physical cores")
    meta = {"role_cpus":dict(zip(ROLES,cpu)), "node":os.uname().nodename,
            "affinity":sorted(os.sched_getaffinity(0)), "cpu_max":Path("/sys/fs/cgroup/cpu.max").read_text().strip()}
    (work/("hardware-"+args.phase+".json")).write_text(json.dumps(meta)+"\n")
    env = dict(os.environ, DOTNET_ROOT=str(base/"dotnet"), DOTNET_ROOT_X64=str(base/"dotnet"),
               DOTNET_PROCESSOR_COUNT="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", PATH=str(base/"dotnet")+":"+os.environ["PATH"],
               LD_LIBRARY_PATH=":".join([str(base/"runtime-libs/icu73"),str(base/"venv/lib/python3.12/site-packages/torch/lib"),
                                         os.environ.get("LD_LIBRARY_PATH","")]))
    def lane(item):
        rank, role = item
        count=6 if args.phase=="warmup" else 18
        for idx in range(rank,count,6):
            name = f"{args.phase}-{idx:03}-{role}"
            cmd=["taskset","-c",str(cpu[rank]), sys.executable,str(Path(__file__).with_name("mech_original.py")),
                 "--role",role,"--index",str(idx),"--base",str(base),"--work",str(work)]
            if args.phase=="warmup":
                cmd.append("--warmup")
            with (work/(name+".log")).open("xb") as log:
                r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            if r.returncode:
                raise RuntimeError(f"{name} exited {r.returncode}")
            folder=work/"original"/args.phase/f"{idx:03}-{role}"
            clocks=json.loads((folder/"roundtrips.json").read_bytes())
            if not clocks or not (folder/"original-profile.jsonl").stat().st_size:
                raise RuntimeError(f"{name} has incomplete instrumentation")
    with ThreadPoolExecutor(max_workers=len(ROLES)) as pool:
        list(pool.map(lane,enumerate(ROLES)))


if __name__=="__main__":
    main()
