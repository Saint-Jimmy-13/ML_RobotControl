#!/bin/bash
set -euo pipefail

# Usage: ./rungpu.bash [command...]
# With no arguments, starts Jupyter Notebook on port 8888 with NVIDIA GPU support.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TTY_FLAGS=()
if [ -t 0 ] && [ -t 1 ]; then
  TTY_FLAGS=(-it)
fi

docker run --rm "${TTY_FLAGS[@]}" \
  --name mlhw1_robotcontrol \
  --gpus all \
  -p 8888:8888 \
  -v "${SCRIPT_DIR}:/workspace" \
  mlhw1_robotcontrol:latest "$@"
