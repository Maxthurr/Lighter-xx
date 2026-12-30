#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

TBB_CMAKE=""
for candidate in \
    "${REPO_ROOT}/build/conan"/TBB-release-*-data.cmake \
    "${REPO_ROOT}/build/conan"/TBB-debug-*-data.cmake; do
    if [[ -f "${candidate}" ]]; then
        TBB_CMAKE="${candidate}"
        break
    fi
done
if [[ -z "${TBB_CMAKE}" ]]; then
    echo "Error: TBB Conan data file not found in ${REPO_ROOT}/build/conan/. Run Conan/CMake setup first." >&2
    exit 1
fi

TBB_PKG="$(sed -n 's/^set(onetbb_PACKAGE_FOLDER_\(RELEASE\|DEBUG\) "\(.*\)")$/\2/p' "${TBB_CMAKE}" | head -n 1)"
if [[ -z "${TBB_PKG}" || ! -d "${TBB_PKG}" ]]; then
    echo "Error: Could not resolve TBB package path from ${TBB_CMAKE}." >&2
    exit 1
fi

CXX="${CXX:-/usr/bin/g++-15}"
if ! command -v "${CXX}" >/dev/null 2>&1; then
    CXX="$(command -v g++ || true)"
fi
if [[ -z "${CXX}" ]]; then
    echo "Error: C++ compiler not found." >&2
    exit 1
fi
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
