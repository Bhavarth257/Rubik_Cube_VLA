#!/usr/bin/env bash
# Creates .venv (Python 3.12, CUDA 13 PyTorch). Index order matters: it reuses cached NVIDIA wheels.
# Needs g++ (the cube rules are C++).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || uv venv --python 3.12 .venv
export UV_HTTP_TIMEOUT=300
uv pip install --python .venv/bin/python "$@" \
  --index https://pypi.nvidia.com --index https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match \
  "torch==2.11.0+cu130" "torchvision==0.26.0+cu130" "lerobot[smolvla,peft,dataset,training]==0.7.1" \
  "mujoco==4.2.0" "mujoco-warp==4.2.0" bitsandbytes gymnasium kociemba pyopengl \
  pytest imageio imageio-ffmpeg pyyaml
if [ ! -d third_party/mujoco_menagerie ]; then  # Shadow Hand model
  git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
  git -C third_party/mujoco_menagerie sparse-checkout set shadow_hand
  git -C third_party/mujoco_menagerie checkout -q c78175e
fi
.venv/bin/python -c 'from envs.cube_model import _library; _library()'  # compile the cube rules
