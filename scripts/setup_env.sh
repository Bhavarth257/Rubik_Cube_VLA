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
  "torch==2.11.0+cu130" "torchvision==0.26.0+cu130" "lerobot[smolvla,peft]==0.7.1" \
  "mujoco==4.2.0" "mujoco-warp==4.2.0" bitsandbytes gymnasium kociemba pyopengl \
  pytest imageio imageio-ffmpeg pyyaml
.venv/bin/python -c 'from envs.cube_model import _library; _library()'  # compile the cube rules
