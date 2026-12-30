#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

NVCC="${NVCC:-/usr/local/cuda-13.5/bin/nvcc}"
if ! command -v "${NVCC}" >/dev/null 2>&1; then
    NVCC="$(command -v nvcc || true)"
fi
if [[ -z "${NVCC}" ]]; then
    echo "Error: nvcc not found." >&2
    exit 1
fi

ARCH="${CUDA_ARCH:-native}"
OUT="/tmp/cuda_matmul_bench"

echo "Compiling cuda_matmul_bench with ${NVCC} (-arch=${ARCH})..."
"${NVCC}" -O3 -std=c++23 -arch="${ARCH}" \
    -I"${REPO_ROOT}/include" \
    -I"${REPO_ROOT}/src" \
    "${SCRIPT_DIR}/cuda_matmul_bench.cu" \
    -o "${OUT}"

echo "Running ${OUT}..."
"${OUT}" "$@"
