#!/usr/bin/env bash
# Run from an isolated KIT under WORK/<run>/kit on the Inspire GPU image.
set -euo pipefail
umask 077
ulimit -c 0
kit="$(cd "$(dirname "$0")" && pwd -P)"
run="$(dirname "$kit")"
work="$(dirname "$run")"
base="$(dirname "$work")"
vocab="$base/v22-eval-20261205/spire-advisor-v1.7.4/vocab"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DOTNET_ROOT="$base/dotnet" DOTNET_EnableCrashReport=0 TORCH_COMPILE_DISABLE=1
export LD_LIBRARY_PATH="$base/runtime-libs/icu73${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$run"
stage=${1:?choose train, evaluate or all}
case "$stage" in train|evaluate|all) ;; *) exit 2 ;; esac
exec > >(tee -a "$run/$stage.log") 2>&1
date -u
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c 'import torch, sys; print(sys.version, torch.__version__); assert torch.cuda.is_available()'
sha256sum "$kit"/*.py "$kit/run_retrain.sh" "$work/v21/kit/collect_v21_truth.py" \
  "$work/v21/host-bin/v21/SpireHost.dll" "$work/v21/models/RadarNet_v21_PRETRAIN_6CHAR.pt" \
  "$base"/v22-eval-20261205/weights/*-ema.pt "$vocab"/{catalog,vocab}.json
train=(python3 -u "$kit/train_radarnet_v22.py" --work-dir "$work" --v22-dir "$work/v22" --vocab-dir "$vocab")
python3 "$kit/verify_arrivals.py" --v21 "$work/v21" --arrival-root "$run/arrival"
if [[ "$stage" == train || "$stage" == all ]]; then
  "${train[@]}" --arrival-root "$run/arrival" --output-dir "$run/models" \
    --seed 20261207 --pretrain-epochs 8 --epochs-ironclad 20 --epochs-other 22 \
    --batch-size 128 --lr-pretrain 4e-4 --lr-finetune 3.2e-4
fi
if [[ "$stage" == evaluate || "$stage" == all ]]; then
  python3 -u "$kit/compare_retrain.py" --device cuda --work-dir "$work" --vocab-dir "$vocab" \
    --arrival-root "$run/arrival" --old-models "$work/v22/models" \
    --new-models "$run/models" --output "$run/paired_eval.json"
fi
date -u
