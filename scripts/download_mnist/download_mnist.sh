#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [target_dir]" >&2
    exit 1
fi

TARGET_DIR="${1:-data/mnist}"
BASE_URL="https://ossci-datasets.s3.amazonaws.com/mnist"
FILES=(
    "train-images-idx3-ubyte"
    "train-labels-idx1-ubyte"
    "t10k-images-idx3-ubyte"
    "t10k-labels-idx1-ubyte"
)

mkdir -p "$TARGET_DIR"

for file in "${FILES[@]}"; do
    dest="${TARGET_DIR}/${file}"
    if [[ -f "$dest" ]]; then
        echo "Already exists: $dest"
        continue
    fi

    gz_dest="${dest}.gz"
    echo "Downloading ${file}.gz..."
    curl -fSL "${BASE_URL}/${file}.gz" -o "$gz_dest"
    echo "Extracting ${file}..."
    gunzip -f "$gz_dest"
done

echo "Done! MNIST files are ready in ${TARGET_DIR}."
