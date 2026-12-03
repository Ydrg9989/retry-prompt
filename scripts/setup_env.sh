#!/usr/bin/env bash
# Usage: bash scripts/setup_env.sh [VENV_DIR] [cpu|gpu|research]
# cpu: the analysis (pip install -e .) with the test and lint tools; gpu: also the extra gen (vLLM, PyTorch, the
# tokenizers and graders); research: the exact environment of the runs (requirements.txt).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RB_SETUP_VENV="${1:-${RB_VENV:-$REPO/.venv}}"
RB_SETUP_PROFILE="${2:-cpu}"
case "$RB_SETUP_PROFILE" in cpu|gpu|research) ;; *) echo "Expected cpu, gpu, or research" >&2; exit 2 ;; esac
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.13 --seed "$RB_SETUP_VENV"
else
  RB_SETUP_INTERPRETER="${RB_PYTHON:-$(command -v python3.13 || true)}"
  if [ -z "$RB_SETUP_INTERPRETER" ]; then
    echo "Install Python 3.13 or uv first; RB_PYTHON may point to an existing standalone Python 3.13." >&2
    exit 1
  fi
  "$RB_SETUP_INTERPRETER" -c 'import pathlib, sys; assert sys.version_info[:2] == (3, 13), "Python 3.13 required"; assert not (pathlib.Path(sys.prefix) / "conda-meta").exists(), "Use standalone Python rather than a conda interpreter"'
  "$RB_SETUP_INTERPRETER" -m venv "$RB_SETUP_VENV"
fi
RB_SETUP_PY="$RB_SETUP_VENV/bin/python"
if [ "$RB_SETUP_PROFILE" = research ]; then
  "$RB_SETUP_PY" -m pip install -r "$REPO/requirements.txt"
  "$RB_SETUP_PY" -m pip install --no-deps -e "$REPO"
elif [ "$RB_SETUP_PROFILE" = gpu ]; then
  "$RB_SETUP_PY" -m pip install -e "$REPO[gen]" pytest ruff
else
  "$RB_SETUP_PY" -m pip install -e "$REPO" pytest ruff
fi
# flashinfer expects CUDA toolkit links not supplied by the pip wheel layout.
if [ "$RB_SETUP_PROFILE" != cpu ]; then
  RB_SETUP_CUDA="$RB_SETUP_VENV/lib/python3.13/site-packages/nvidia/cu13"
  if [ -d "$RB_SETUP_CUDA/lib" ]; then
    [ -e "$RB_SETUP_CUDA/lib64" ] || ln -s lib "$RB_SETUP_CUDA/lib64"
    [ -e "$RB_SETUP_CUDA/lib/libcudart.so" ] || ln -s libcudart.so.13 "$RB_SETUP_CUDA/lib/libcudart.so"
    RB_SETUP_DRIVER="${RB_CUDA_DRIVER_LIBRARY:-}"
    if [ -z "$RB_SETUP_DRIVER" ] && command -v ldconfig >/dev/null 2>&1; then
      RB_SETUP_DRIVER="$(ldconfig -p 2>/dev/null | awk '/libcuda.so.1 / && !found {print $NF; found=1}')"
    fi
    if [ -n "$RB_SETUP_DRIVER" ] && [ -f "$RB_SETUP_DRIVER" ]; then
      mkdir -p "$RB_SETUP_CUDA/lib/stubs"
      [ -e "$RB_SETUP_CUDA/lib/stubs/libcuda.so" ] || ln -s "$RB_SETUP_DRIVER" "$RB_SETUP_CUDA/lib/stubs/libcuda.so"
    else
      echo "CUDA driver library not found; configure RB_CUDA_DRIVER_LIBRARY before GPU generation." >&2
    fi
  fi
fi
"$RB_SETUP_PY" -m pip check
printf 'Environment ready. Activate with: export RB_VENV=%q; source %q\n' "$RB_SETUP_VENV" "$REPO/scripts/env.sh"
