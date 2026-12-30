# Lighter++

A lightweight PyTorch-like deep learning framework in C++ and CUDA.

> **Work in progress:** Lighter++ is still under active development. Its API, architecture, and feature set may evolve as the project progresses. Its primary goal is to explore the inner workings of a deep learning framework and provide a minimalistic, educational implementation of its core concepts. It is not intended for production use or performance-critical applications, nor does it aim to match PyTorch in terms of performance or practicality.

This project follows a low AI code philosophy. AI has only been used for project structure and setup, debugging, documentation, tests, and minor code generation. The core logic and implementation are mostly human-written.

## Roadmap

### Core milestones

- [x] Device-agnostic Storage
- [x] Tensor support for both CPU and GPU
- [x] Autograd engine
- [x] Arithmetic operations and common mathematical functions
- [x] Basic Linear layer, common loss functions, and optimizers
- [x] Datasets and DataLoaders
- [x] Better type handling and project refactor
- [x] **XOR and MNIST training using the complete framework**
  - Benchmark comparisons between Lighter++ and PyTorch.
- [ ] Convolutional layers (with pooling and batch normalization) *(work in progress)*
- [ ] Image recognition benchmark comparison

### Future extensions

- [ ] Switch to asynchronous CUDA memory management and add multi-device support
- [ ] Recurrent layers
- [ ] Attention layers

The future extensions are stretch goals rather than guaranteed milestones. The main objective is to reach the MNIST training and benchmarking milestone, with the remaining features depending on available time.

## Prerequisites

- **C++23 compiler** (tested with GCC 15)
- **CMake 3.27+**
- **Ninja** (recommended; used by the CMake presets)
- **Conan 2** (installs `onetbb/2023.1.0`, and `gtest/1.18.0` when building tests)
- **CUDA Toolkit** *(optional)* — enabled by default via `LIGHTER_ENABLE_CUDA=ON`

## Installation

Clone the repository and install dependencies with Conan:

```bash
git clone https://github.com/Maxthurr/Lighter-xx.git
cd Lighter-xx

# Release dependencies
conan install . --output-folder=build/conan --build=missing -s build_type=Release

# Or with test dependencies (GoogleTest) for Debug
conan install . --output-folder=build/conan --build=missing -s build_type=Debug -o with_tests=True
```

Configure and build using the CMake presets:

```bash
cmake --preset release
cmake --build build/release -j
```

For a Debug build with unit tests:

```bash
cmake --preset debug
cmake --build build/debug -j
ctest --test-dir build/debug --output-on-failure
```

To build without CUDA or to enable the MNIST example, pass CMake cache flags:

```bash
cmake --preset release -DLIGHTER_ENABLE_CUDA=OFF -DLIGHTER_BUILD_EXAMPLES=ON
cmake --build build/release -j
```

> **Note:** The presets in [CMakePresets.json](CMakePresets.json) hardcode `/usr/bin/g++-15` and `/usr/local/cuda-13.5/bin/nvcc`. If your toolchain lives elsewhere, override `-DCMAKE_CXX_COMPILER`, `-DCMAKE_CUDA_COMPILER`, and `-DCMAKE_CUDA_HOST_COMPILER` (or configure without a preset).

## Quickstart

Include `<lighter/lighter.hpp>` and link against the `Lighter::Lighter` CMake target:

```cpp
#include <iostream>
#include <lighter/lighter.hpp>

int main()
{
    using namespace lighter;

    Tensor x = Tensor({2.0f, 3.0f}, {2}, Device::CPU, true);
    Tensor y = (x * x + 1.0f).sum();
    y.backward();

    std::cout << "y = " << y.item<float>() << "\n";
    std::cout << "dy/dx = [" << x.grad()[0].item<float>() << ", "
              << x.grad()[1].item<float>() << "]\n";
    return 0;
}
```

For a full training loop (MLP + `DataLoader` + `CrossEntropyLoss` + `Adam`) and its 1:1 PyTorch equivalent, see [examples/mnist/README.md](examples/mnist/README.md).

## API Documentation

To generate the HTML API documentation locally with Doxygen:

```bash
doxygen Doxyfile
```

The Doxygen API documentation is also available on [github pages](https://maxthurr.github.io/Lighter-xx/).

## Acknowledgements

Lighter++ uses [doxygen-awesome-css](https://github.com/jothepro/doxygen-awesome-css) for its generated API documentation styling.

Thanks to its contributors for maintaining the project.

## License

This project is distributed under MIT license. See [LICENSE](LICENSE) for more information.
