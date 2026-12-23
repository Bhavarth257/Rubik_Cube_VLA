#!/usr/bin/env bash
# Fine-tune the pretrained SmolVLA on a recorded dataset (action expert only, vision-language part frozen).
# Usage: scripts/train_smolvla.sh DATASET NAME STEPS [SEED]     e.g. scripts/train_smolvla.sh rubik_d1_train smolvla_d1 20000 0
# 8 frames per step; a checkpoint every 5000 steps and at the end, in runs/phase4/NAME_sSEED. Nothing is uploaded.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export HF_HUB_OFFLINE=1
DATASET=$1 NAME=$2 STEPS=$3 SEED=${4:-0}
exec systemd-inhibit --what=sleep:idle --why="SmolVLA training" .venv/bin/lerobot-train \
  --policy.path=lerobot/smolvla_base --policy.push_to_hub=false --trackio.push_to_hub=false \
  --policy.chunk_size=20 --policy.n_action_steps=20 \
  --dataset.repo_id="$DATASET" --dataset.root="datasets/$DATASET" \
  --rename_map='{"observation.images.top":"observation.images.camera1","observation.images.side":"observation.images.camera2"}' \
  --accelerator.mixed_precision=bf16 --batch_size=8 --num_workers=4 \
  --steps="$STEPS" --save_freq=5000 --log_freq=100 --env_eval_freq=0 \
  --seed="$SEED" --output_dir="runs/phase4/${NAME}_s$SEED" --job_name="${NAME}_s$SEED"
