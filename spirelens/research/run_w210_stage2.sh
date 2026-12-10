#!/usr/bin/env bash
set -euo pipefail
umask 077
CHARS="${1:?Usage: run_w210_stage2.sh CHARS TAG}"
TAG="${2:?Usage: run_w210_stage2.sh CHARS TAG}"
python3 -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print("GPU:", torch.cuda.get_device_name(0))'
python3 -u -B "/inspire/hdd/global_user/260107800031/sts2-parity/interp-advisor-20261205/v23_6k/kit/train_radarnet_v23.py" \
  --output-dir "/inspire/hdd/global_user/260107800031/sts2-parity/interp-advisor-20261205/v23_6k/models_v23_run1" \
  --pretrain-ckpt-in "/inspire/hdd/global_user/260107800031/sts2-parity/interp-advisor-20261205/v23_6k/models_v23_run1/RadarNet_v23_PRETRAIN_6CHAR.pt" \
  --chars "$CHARS" \
  --disable-tf32 \
  2>&1 | tee "/inspire/hdd/global_user/260107800031/sts2-parity/interp-advisor-20261205/v23_6k/logs/w210_stage2_${TAG}.log"
