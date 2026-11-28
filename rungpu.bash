#!/bin/bash
set -euo pipefail

# Usage: ./rungpu.bash [command...]
# With no arguments, starts Jupyter Notebook on http://127.0.0.1:8888 with NVIDIA GPU support.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TTY_FLAGS=()
if [ -t 0 ] && [ -t 1 ]; then
  TTY_FLAGS=(-it)
fi

docker run --rm "${TTY_FLAGS[@]}" \
  --gpus all \
  -u "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e MPLCONFIGDIR=/tmp/matplotlib \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -p 127.0.0.1:8888:8888 \
  -v "${SCRIPT_DIR}:/workspace" \
  mlhw1_robotcontrol:latest "$@"
