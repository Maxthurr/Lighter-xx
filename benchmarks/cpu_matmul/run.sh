#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

TBB_CMAKE="${REPO_ROOT}/build/conan/TBB-debug-x86_64-data.cmake"
if [[ ! -f "${TBB_CMAKE}" ]]; then
    echo "Error: ${TBB_CMAKE} not found. Run Conan/CMake setup first." >&2
    exit 1
fi

TBB_PKG="$(sed -n 's/^set(onetbb_PACKAGE_FOLDER_DEBUG "\(.*\)")$/\1/p' "${TBB_CMAKE}")"
if [[ -z "${TBB_PKG}" || ! -d "${TBB_PKG}" ]]; then
    echo "Error: Could not resolve TBB package path from ${TBB_CMAKE}." >&2
    exit 1
fi

CXX="${CXX:-/usr/bin/g++-15}"
OUT="/tmp/cpu_matmul_bench"

echo "Compiling cpu_matmul_bench with ${CXX}..."
"${CXX}" -O3 -march=native -std=c++23 \
    -I"${REPO_ROOT}/include" \
    -I"${REPO_ROOT}/src" \
    -I"${TBB_PKG}/include" \
    "${SCRIPT_DIR}/cpu_matmul_bench.cpp" \
    -L"${TBB_PKG}/lib" \
    -Wl,-rpath,"${TBB_PKG}/lib" \
    -ltbb \
    -o "${OUT}"

echo "Running ${OUT}..."
"${OUT}" "$@"
