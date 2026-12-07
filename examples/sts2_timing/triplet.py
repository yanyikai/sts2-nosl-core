"""One original and two independent simulator games per fresh sample, with one resident SpireNet actor."""
import argparse
from itertools import permutations
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from sts2_timing.run import INPUTS,load_panel,sha

ENGINES=("original","legacy","corrected")
PROBE_SHA="30e5cd18f554fb1b72b2175f09cc679d4fbbff9593926f88f8f7c7fe616566f6"
OLD_CORE="da89e5ad9e503063fde30707849e66cacf36241160ca4cb22742e224576c597f"
NEW_CORE="7a1c48a28dfd463062c1d5f835fc60b415a407fcb5a9939d4ac2015bc396ca59"


def publish(path,value):
    temp=path.with_name(path.name+".part")
    with temp.open("x",encoding="utf-8") as out:
        json.dump(value,out,sort_keys=True,allow_nan=False);out.write("\n");out.flush();os.fsync(out.fileno())
    os.link(temp,path);temp.unlink()


def cores(n):
    selected=[];groups=set()
    for cpu in sorted(os.sched_getaffinity(0)):
        topo=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        group=(topo/"physical_package_id").read_text().strip(),(topo/"core_id").read_text().strip()
        if group not in groups:selected.append(cpu);groups.add(group)
        if len(selected)==n:return selected
    raise ValueError("Fewer distinct physical CPU cores than requested")


def setup(base,root,n):
    if n!=6:raise ValueError("The six permutations require six physical-core workers")
    registry=json.loads((root/"seed-registry.json").read_bytes())
    hashes=registry["files"]
    panel=load_panel(root,"panel",hashes["panel"]);warm=load_panel(root,"warmup",hashes["warmup"])
    if len(panel)!=24 or len(warm)!=6 or set(panel)&set(warm):raise ValueError("Wrong experiment size")
    from sts2_timing.fresh_panel import native_identity
    import hashlib
    ident=native_identity()
    ids={ident(seed) for seed in panel+warm}
    history=[base/name for name in registry["previous"]]
    history.extend(root.parent/"mech"/name for name in ("panel.txt","warmup.txt"))
    other={ident(s) for path in history for s in path.read_text(encoding="utf-8-sig").splitlines()}
    local={v.strip().lower() for v in (root.parent/"local-mech-fingerprints.txt").read_text().splitlines() if v.strip()}
    private_hashes={hashlib.sha256(x.to_bytes(8,"big")).hexdigest() for x in ids}
    if len(ids)!=30 or ids & other or private_hashes & local:raise ValueError("Reused game RNG identity")
    old=base/"timing-ironclad-24/wide-event/bin"
    corrected=base/"efficiency-1203/combined/host/Sts2Sim.Core.dll"
    if (sha(old/"PolicyProbe.dll"),sha(old/"Sts2Sim.Core.dll"),sha(corrected))!=(PROBE_SHA,OLD_CORE,NEW_CORE):
        raise ValueError("Frozen simulator binaries do not match")
    assets={file:sha(base/file) for file in INPUTS}
    for label in ("legacy","corrected"):
        dest=root/"engines"/label;dest.mkdir(parents=True)
        for name in ("PolicyProbe.dll","System.IO.Hashing.dll","PolicyProbe.runtimeconfig.json","PolicyProbe.deps.json","Sts2Sim.Core.dll"):
            source=corrected if label=="corrected" and name=="Sts2Sim.Core.dll" else old/name
            shutil.copyfile(source,dest/name);assets[str((dest/name).relative_to(base))]=sha(dest/name)
    for d in ("episodes","starts","observations","workers"): (root/d).mkdir()
    reports=dict(panel_sha256=hashes["panel"],warmup_sha256=hashes["warmup"],inputs=assets,
                 excluded_server_and_mechanics_identities=len(other),excluded_local_hashes=len(local),
                 cpus=cores(n),node=socket.gethostname(),cpu_quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
                 python=sys.version,platform=os.uname().release,order=list(permutations(ENGINES)),
                 code={str(p.relative_to(HERE.parent)):sha(p) for p in sorted(HERE.parent.rglob("*.py"))})
    publish(root/"triplet-config.json",reports)


def worker(base,root,rank):
    cfg=json.loads((root/"triplet-config.json").read_bytes())
    cpu=cfg["cpus"][rank];os.sched_setaffinity(0,{cpu})
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from sts2_timing.measured_policy import MeasuredPolicy
    from sts2_timing.original import make_original
    from sts2_timing.simulator import make_simulator
    tick=time.perf_counter();policy=MeasuredPolicy(base);load_s=time.perf_counter()-tick
    engines={"original":make_original(base,policy)}
    for label in ("legacy","corrected"): engines[label]=make_simulator(base,policy,root/"engines"/label/"PolicyProbe.dll")
    publish(root/"workers"/f"{rank}.json",dict(cpu=cpu,load_model_s=load_s,torch=torch.__version__,
            torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads()))
    panel=load_panel(root,"panel",cfg["panel_sha256"]);warm=load_panel(root,"warmup",cfg["warmup_sha256"])

    def one(stage,i,name,seed):
        key=f"{stage}-{i:03}-{name}"
        # This durable identity is acquired before HostProcess.reset_with. An interrupted
        # or already-completed original is never started again.
        claim=root/"starts"/key
        with claim.open("x") as f:
            json.dump(dict(stage=stage,index=i,engine=name,cpu=cpu,seed=seed),f);f.flush();os.fsync(f.fileno())
        start=time.perf_counter();before=os.times()
        try:
            result=engines[name](seed)
            after=os.times()
            if result["steps"]!=len(policy.frames):raise ValueError("Action count does not match the frame journal")
            extra=policy.finish(root/"observations"/(key+".bin.gz"))
            result.update(**extra,process_cpu_s=after.user+after.system-before.user-before.system,
                          host_cpu_s=after.children_user+after.children_system-before.children_user-before.children_system)
        except Exception as exc:
            traceback.print_exc()
            result=dict(outcome="error",error_type=type(exc).__name__,private_error=str(exc).replace(seed,"[redacted]"),
                        seconds=time.perf_counter()-start,steps=len(policy.frames))
        publish(root/"episodes"/(key+".json"),dict(index=i,engine=name,stage=stage,cpu=cpu,**result))
        print(stage,i,name,result["outcome"],result["steps"],flush=True)
        return result["outcome"] in ("win","loss")

    for engine in cfg["order"][rank]:
        if not one("warmup",rank,engine,warm[rank]):
            (root/"warmup-failed").touch();return 2
    while len(list((root/"episodes").glob("warmup-*.json")))<18:
        if (root/"warmup-failed").exists():return 2
        time.sleep(1)
    if any(json.loads(p.read_bytes())["outcome"] not in ("win","loss") for p in (root/"episodes").glob("warmup-*.json")):
        return 2
    natural=True
    for i in range(rank,len(panel),len(cfg["cpus"])):
        order=cfg["order"][(rank+i//len(cfg["cpus"]))%len(cfg["order"])]
        for engine in order:natural=one("formal",i,engine,panel[i]) and natural
    return 0 if natural else 1


def launch(base,root):
    setup(base,root,6)
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",DOTNET_PROCESSOR_COUNT="1",
             DOTNET_ROOT=str(base/"dotnet"),DOTNET_ROOT_X64=str(base/"dotnet"),PATH=str(base/"dotnet")+":"+os.environ["PATH"],
             LD_LIBRARY_PATH=":".join((str(base/"venv/lib/python3.12/site-packages/torch/lib"),
                                      str(base/"runtime-libs/icu73"),os.getenv("LD_LIBRARY_PATH",""))))
    start=time.perf_counter()
    processes=[]
    for rank in range(6):
        with (root/"workers"/f"{rank}.log").open("x") as out:
            processes.append(subprocess.Popen([sys.executable,"-B",str(HERE/"triplet.py"),"--base",str(base),
                "--root",str(root),"--rank",str(rank)],stdout=out,stderr=subprocess.STDOUT,env=env))
    while any(p.poll() is None for p in processes):
        if any(p.poll() not in (None,0) for p in processes) and len(list((root/"episodes").glob("warmup-*.json")))<18:
            (root/"warmup-failed").touch()
        time.sleep(2)
    cfg=json.loads((root/"triplet-config.json").read_bytes())
    fixed=all(sha(base/file)==expected for file,expected in cfg["inputs"].items())
    codes=[p.returncode for p in processes]
    publish(root/"exit.json",dict(codes=codes,inputs_unchanged=fixed,wall_s=time.perf_counter()-start))
    return int(any(codes) or not fixed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--rank",type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux":p.error("Run on the authorized Inspire Linux CPU node")
    os.umask(0o077);base=a.base.resolve(strict=True);root=a.root.resolve(strict=True)
    sys.exit(launch(base,root) if a.rank is None else worker(base,root,a.rank))
