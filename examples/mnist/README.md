# MNIST Example

A minimal MLP training loop implemented in both **Lighter++** ([mnist.cpp](mnist.cpp)) and **PyTorch** ([mnist.py](mnist.py)) with matching hyperparameters (`seed=42`, `epochs=5`, `batch_size=64`, `lr=1e-3`, 2 hidden layers of size 128, `CrossEntropyLoss`, `Adam`).

Both scripts expect the dataset at `./data/mnist/` relative to the repository root.
You can either change `DATA_DIR` to your dataset location or run the provided download script.

## 1. Download the dataset

From the repository root:

```bash
# Linux / macOS
./scripts/download_mnist/download_mnist.sh

# Windows (PowerShell)
./scripts/download_mnist/download_mnist.ps1
```

The script takes an optional target directory argument.

## 2. Build and run Lighter++ (`mnist.cpp`)

Enable examples when configuring CMake:

```bash
cmake --preset release -DLIGHTER_BUILD_EXAMPLES=ON
cmake --build build/release -j
./build/release/lighter_mnist
```

To run on CPU only, pass `-DLIGHTER_ENABLE_CUDA=OFF` when configuring.

## 3. Run the PyTorch equivalent (`mnist.py`)

Requires `torch` and `torchvision`:

```bash
python3 examples/mnist/mnist.py
```

## Benchmarks

A benchmark comparison and analysis against PyTorch is available in [benchmarks/mnist/mnist_analysis.md](../../benchmarks/mnist/mnist_analysis.md).
