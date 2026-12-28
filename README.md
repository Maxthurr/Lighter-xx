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
- [ ] Better type handling and project refactor *(work in progress)*
- [ ] **XOR and MNIST training using the complete framework** *(work in progress)*
  - Benchmark comparisons between Lighter++ and PyTorch.

### Future extensions

- [ ] Convolutional layers (with pooling and batch normalization)
- [ ] Image recognition benchmark comparison
- [ ] Switch to asynchronous CUDA memory management and add multi-device support
- [ ] Recurrent layers
- [ ] Attention layers

The future extensions are stretch goals rather than guaranteed milestones. The main objective is to reach the MNIST training and benchmarking milestone, with the remaining features depending on available time.

## Acknowledgements

Lighter++ uses [doxygen-awesome-css](https://github.com/jothepro/doxygen-awesome-css) for its generated API documentation styling.

Thanks to its contributors for maintaining the project.

## License

This project is distributed under MIT license. See [LICENSE](LICENSE) for more information.
