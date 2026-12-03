#!/usr/bin/env bash
# Source from any directory. Override RB_VENV for an existing environment.
_RB_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RB_VENV="${RB_VENV:-$_RB_REPO/.venv}"
export PATH="$RB_VENV/bin:$PATH"
_RB_CUDA="$RB_VENV/lib/python3.13/site-packages/nvidia/cu13"
if [ -d "$_RB_CUDA" ]; then
  export CUDA_HOME="${CUDA_HOME:-$_RB_CUDA}"
  export PATH="$CUDA_HOME/bin:$PATH"
fi
# Set NCCL_P2P_DISABLE=1 explicitly only on hosts that need that workaround.
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
unset _RB_REPO _RB_CUDA
