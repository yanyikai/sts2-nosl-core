#!/usr/bin/env bash
# Invoke under srun with one task per node. Use the shared run/kit layout.
set -euo pipefail
umask 077
ulimit -c 0
kit="$(cd "$(dirname "$0")" && pwd -P)"
run="$(dirname "$kit")"
work="$(dirname "$run")"
base="$(dirname "$work")"
cd "$run"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DOTNET_ROOT="$base/dotnet" DOTNET_EnableCrashReport=0 CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="$base/runtime-libs/icu73${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
chars=(IRONCLAD SILENT DEFECT REGENT NECROBINDER FOOL)
role="${chars[${SLURM_PROCID:-0}]}"
stage=${1:?choose smoke or collect}
exec > >(tee -a "$run/$stage-$role.log") 2>&1
date -u
echo "stage=$stage role=$role"
python3 -c 'import sys,torch; print(sys.version,torch.__version__)'
sha256sum "$kit"/*.py "$kit/run_arrival_cpu.sh" "$work/v21/kit/collect_v21_truth.py" \
  "$work/v21/host-bin/v21/SpireHost.dll" "$base"/v22-eval-20261205/weights/"$role"-*-ema.pt
cmd=(python3 -u "$kit/collect_arrival_cpu.py" --v21 "$work/v21" --char "$role" --shard-size 1)
case "$stage" in
  smoke)
    "${cmd[@]}" --out-dir "$run/cpu_smoke" --workers 4 --limit 4
    python3 -u "$kit/train_radarnet_v22.py" --check-data-only --strict-inputs --skip-arrival \
      --work-dir "$work" --v22-dir "$work/v22" --vocab-dir "$base/v22-eval-20261205/spire-advisor-v1.7.4/vocab"
    ;;
  collect)
    test -s "$run/cpu_smoke/v21_truth_ironclad/verified.json"
    "${cmd[@]}" --out-dir "$run/arrival" --workers 50
    ;;
  *) exit 2 ;;
esac
date -u
