#!/bin/bash
set -euo pipefail

# Usage: ./build.bash [Dockerfile] [tag]
IMAGENAME="mlhw1_robotcontrol"
DOCKERFILE="${1:-Dockerfile}"
VERSION="${2:-latest}"

docker build -t "${IMAGENAME}:${VERSION}" -f "${DOCKERFILE}" .
