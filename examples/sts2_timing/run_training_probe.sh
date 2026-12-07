#!/usr/bin/env bash
# Run the three independent measurements on one allocated Inspire GPU instance.
set -eu
umask 077
ulimit -c 0 2>/dev/null || true
export DOTNET_EnableCrashReport=0
base=${1:?personal sts2-parity root}
out=${2:?new result directory}
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export DOTNET_ROOT="$base/dotnet"
export SPIREHOST_GAME_DIR="$base/original/spirenet-2.1/host/game"
export LD_LIBRARY_PATH="$base/runtime-libs/icu73${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
panel=b207a39e99c4f7e964ea1727ee0eae098916d15dccd1e4a673cf5a9d2904dba6
wire="$base/formal/$panel/wire/IRONCLAD/000000.wire.gz"
cd "$here"
{
    date -u
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    lscpu | grep -E '^Model name:|^CPU\(s\):'
    python -c 'import numpy,torch,sys; print(sys.version, numpy.__version__,torch.__version__,torch.cuda.is_available())'
    sha256sum "$wire"
} > "$out/machine.txt"
cat "$out/machine.txt"
failed=0
measure() {
    label=$1
    shift
    if timeout 180s python -u -B "$@" >"$out/$label.log" 2>&1; then
        echo "$label OK"
    else
        echo "$label FAILED"
        tail -18 "$out/$label.log"
        failed=1
    fi
}
if [[ ${3:-baseline} == graphs ]]; then
    measure plain actor_probe.py --base "$base" --device cuda --envs 16 --warmup-seconds 8 --seconds 15 --out "$out/plain"
    measure graph actor_probe.py --base "$base" --device cuda --envs 8 16 --warmup-seconds 16 --seconds 20 --cuda-graphs --out "$out/graph"
    exit "$failed"
fi
measure paired paired_inference.py --base "$base" --input "$wire" --out "$out/paired.json"
measure actor-cpu actor_probe.py --base "$base" --device cpu --envs 1 8 --seconds 15 --warmup-seconds 5 --out "$out/cpu"
measure actor-gpu actor_probe.py --base "$base" --device cuda --envs 1 8 16 --seconds 15 --warmup-seconds 5 --out "$out/gpu"
measure ppo ppo_probe.py --base "$base" --input "$wire" --out "$out/ppo.json"
exit "$failed"
