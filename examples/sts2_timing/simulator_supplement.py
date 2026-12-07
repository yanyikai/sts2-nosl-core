"""Benchmark an additional fixed simulator core on the registered P panel without launching an original."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from sts2_timing.triplet import PROBE_SHA,publish
from sts2_timing.run import load_panel,sha


def worker(base,root,output,rank):
    cfg=json.loads((root/"triplet-config.json").read_bytes())
    cpu=cfg["cpus"][rank]
    os.sched_setaffinity(0,{cpu})
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from sts2_timing.measured_policy import MeasuredPolicy
    from sts2_timing.simulator import make_simulator
    tick=time.perf_counter();policy=MeasuredPolicy(base)
    publish(output/"workers"/f"{rank}.json",dict(cpu=cpu,load_model_s=time.perf_counter()-tick))
    game=make_simulator(base,policy,output/"host/PolicyProbe.dll")
    for stage,indices in (("warmup",[rank]),("formal",range(rank,24,6))):
        seeds=load_panel(root,"panel" if stage=="formal" else "warmup",cfg["panel_sha256" if stage=="formal" else "warmup_sha256"])
        for i in indices:
            key=f"{stage}-{i:03}-latest"
            publish(output/"starts"/key,dict(index=i,stage=stage,seed=seeds[i],cpu=cpu))
            before=os.times()
            result=game(seeds[i])
            after=os.times()
            if result["steps"]!=len(policy.frames):raise ValueError("Missing policy decisions")
            result.update(**policy.finish(output/"observations"/(key+".bin.gz")),
                          process_cpu_s=after.user+after.system-before.user-before.system,
                          host_cpu_s=after.children_user+after.children_system-before.children_user-before.children_system)
            publish(output/"episodes"/(key+".json"),dict(index=i,engine="latest",stage=stage,cpu=cpu,**result))
            print(key,result["outcome"],result["steps"],flush=True)
    return 0


def launch(base,root,output,core,expected):
    if not (root/"public/summary.json").exists() or sha(core)!=expected:
        raise ValueError("The main timing and postprocessing must be finished and the new core SHA must match")
    output.mkdir(parents=True)
    for name in ("host","starts","episodes","observations","workers"): (output/name).mkdir()
    for f in (root/"engines/legacy").iterdir():
        shutil.copyfile(core if f.name=="Sts2Sim.Core.dll" else f,output/"host"/f.name)
    if sha(output/"host/PolicyProbe.dll")!=PROBE_SHA or sha(output/"host/Sts2Sim.Core.dll")!=expected:raise ValueError("Staged assembly hash mismatch")
    cfg=json.loads((root/"triplet-config.json").read_bytes())
    publish(output/"config.json",dict(parent_sha=sha(root/"triplet-config.json"),sha256=expected,panel_sha256=cfg["panel_sha256"],
            cpus=cfg["cpus"],workers=6,code={f.name:sha(f) for f in sorted(HERE.glob("*.py"))}))
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",DOTNET_PROCESSOR_COUNT="1",
             DOTNET_ROOT=str(base/"dotnet"),DOTNET_ROOT_X64=str(base/"dotnet"),PATH=str(base/"dotnet")+":"+os.environ["PATH"],
             LD_LIBRARY_PATH=":".join((str(base/"venv/lib/python3.12/site-packages/torch/lib"),
                                      str(base/"runtime-libs/icu73"),os.getenv("LD_LIBRARY_PATH",""))))
    procs=[]
    for rank in range(6):
        with (output/"workers"/f"{rank}.log").open("x") as log:
            procs.append(subprocess.Popen([sys.executable,"-B",str(HERE/"simulator_supplement.py"),"--base",str(base),
                "--root",str(root),"--output",str(output),"--core",str(core),"--core-sha",expected,"--rank",str(rank)],
                env=env,stdout=log,stderr=subprocess.STDOUT))
    codes=[p.wait() for p in procs]
    publish(output/"exit.json",dict(codes=codes,frozen=sha(core)==sha(output/"host/Sts2Sim.Core.dll")==expected))
    return int(any(codes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("base","root","output","core"):p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--core-sha",required=True);p.add_argument("--rank",type=int,help=argparse.SUPPRESS)
    a=p.parse_args()
    if sys.platform!="linux":p.error("Run on the original timing node")
    os.umask(0o077)
    sys.exit(launch(a.base,a.root,a.output,a.core,a.core_sha) if a.rank is None else worker(a.base,a.root,a.output,a.rank))
