# Matmul Benchmark Analysis

Analysis of the measured FP32 matrix multiplication kernels in [cpu_matmul/](cpu_matmul/) and [cuda_matmul/](cuda_matmul/).

## Running the benchmarks

Both benchmarks include a `run.sh` script that compiles the standalone driver into `/tmp/` with `-O3 -std=c++23` and forwards any extra CLI arguments straight to the binary.

```bash
# CPU (requires Conan TBB metadata in build/conan/)
./benchmarks/matmul/cpu_matmul/run.sh
./benchmarks/matmul/cpu_matmul/run.sh [bench_args...]

# CUDA (falls back to `nvcc` on PATH if the default path is missing)
./benchmarks/matmul/cuda_matmul/run.sh
./benchmarks/matmul/cuda_matmul/run.sh [bench_args...]
```

| Script | Env overrides | Notes |
| --- | --- | --- |
| [cpu_matmul/run.sh](cpu_matmul/run.sh) | `CXX` (default `/usr/bin/g++-15`, falls back to `g++` on `PATH`) | Reads TBB include/lib paths from `build/conan/TBB-{release,debug}-*-data.cmake` and compiles with `-march=native` |
| [cuda_matmul/run.sh](cuda_matmul/run.sh) | `NVCC` (default `/usr/local/cuda-13.5/bin/nvcc`), `CUDA_ARCH` (default `native`) | Compiles with `-arch="${CUDA_ARCH}"` |

### CLI arguments

| Flag | Description | CPU default | CUDA default |
| --- | --- | ---: | ---: |
| `--min <size>` | Minimum square matrix size | `256` | `256` |
| `--max <size>` | Maximum square matrix size | `2048` | `4096` |
| `--step <size>` | Linear size increment | double each step | double each step |
| `--iters <n>` | Timed iterations averaged per size | `3` | `5` |
| `--warmup <n>` | Warmup iterations per size | `1` | `2` |
| `--seed <n>` | RNG seed | `42` | `42` |
| `-h`, `--help` | Print usage and exit | — | — |

## CPU Matmul

Source: [cpu_matmul/cpu_matmul_bench.cpp](cpu_matmul/cpu_matmul_bench.cpp) · Raw output: [cpu_matmul/benchmark_result.txt](cpu_matmul/benchmark_result.txt)  
Config: `min=256, max=4096, step=x2, iters=3, warmup=1, seed=42`

| Size | `i-k-j` | `regblock 4x16` | `pkd 6x16 avx2` | Best vs `i-k-j` | Max diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 0.23 ms (148.59 GF/s) | 0.23 ms (143.60 GF/s) | **0.18 ms (184.43 GF/s)** | 1.24× | 0.0e+00 |
| 512×512 | 2.86 ms (93.94 GF/s) | 3.13 ms (85.83 GF/s) | **2.19 ms (122.85 GF/s)** | 1.31× | 0.0e+00 |
| 1024×1024 | 15.08 ms (142.43 GF/s) | 17.75 ms (120.99 GF/s) | **12.59 ms (170.63 GF/s)** | 1.20× | 0.0e+00 |
| 2048×2048 | 138.63 ms (123.93 GF/s) | **100.82 ms (170.41 GF/s)** | 125.85 ms (136.51 GF/s) | 1.38× (`regblock`) | 1.7e-04 |
| 4096×4096 | 1971.64 ms (69.71 GF/s) | 1006.42 ms (136.56 GF/s) | **666.58 ms (206.19 GF/s)** | **2.96×** | 3.5e-04 |

### Key takeaways

- **Cache packing dominates past L3:** At `4096×4096`, each FP32 matrix is `64 MB`, exceeding the Ryzen 5 5600X's 32 MB L3 cache. `i-k-j` falls from `142.43 GF/s` (at `1024×1024`) to `69.71 GF/s`, while `pkd 6x16 avx2` hits its peak of **`206.19 GF/s` (`2.96×` faster than `i-k-j`)** by keeping packed panels L1/L2-resident.
- **Dips at `512×512` (all kernels) and `2048×2048` (`pkd 6x16`):** With `iters=3, warmup=1`, these dips are likely power-of-2 cache-set aliasing / L2 conflict misses combined with scheduling jitter. Increasing `iters` (e.g., to 10+) would confirm whether the `2048×2048` inversion between `regblock 4x16` and `pkd 6x16` is real or noise.
- **Numerical accuracy:** Exact match (`0.0`) up to `1024×1024`, with minor expected FP32 reassociation drift (`1.7e-04` at `2048×2048`, `3.5e-04` at `4096×4096`).

## CUDA Matmul

Source: [cuda_matmul/cuda_matmul_bench.cu](cuda_matmul/cuda_matmul_bench.cu) · Raw output: [cuda_matmul/benchmark_result.txt](cuda_matmul/benchmark_result.txt)  
GPU: NVIDIA GeForce RTX 3060 Ti · Config: `min=256, max=4096, step=x2, iters=5, warmup=2, seed=42`

| Size | `tiled16` | `64x64/4x4` | `64x64 f4` | `128x128 f4` | Best/Naive | Max diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 0.03 ms (1011.36 GF/s) | 0.04 ms (844.54 GF/s) | **0.02 ms (1503.12 GF/s)** | 0.06 ms (559.42 GF/s) | 2.15× | 0.0e+00 |
| 512×512 | 0.22 ms (1248.30 GF/s) | 0.10 ms (2818.75 GF/s) | **0.06 ms (4504.19 GF/s)** | 0.12 ms (2148.72 GF/s) | 4.69× | 0.0e+00 |
| 1024×1024 | 1.65 ms (1298.06 GF/s) | 0.53 ms (4045.43 GF/s) | **0.33 ms (6468.70 GF/s)** | 0.33 ms (6417.23 GF/s) | 6.74× | 0.0e+00 |
| 2048×2048 | 12.37 ms (1389.21 GF/s) | 3.25 ms (5291.83 GF/s) | **2.23 ms (7714.44 GF/s)** | 2.64 ms (6509.36 GF/s) | **7.91×** | 0.0e+00 |
| 4096×4096 | 93.30 ms (1473.15 GF/s) | 27.22 ms (5049.61 GF/s) | 20.31 ms (6767.53 GF/s) | **17.38 ms (7908.66 GF/s)** | 7.61× | 0.0e+00 |

### Key takeaways

- **Tile-size crossover between `2048×2048` and `4096×4096`:**
  - From `256×256` to `2048×2048`, `64x64 f4` leads (`1.50`–`7.71 TF/s`) because smaller tiles spawn 4× as many thread blocks to saturate the RTX 3060 Ti's 38 SMs. At `256×256`, `128x128 f4` launches only `2×2 = 4` blocks.
  - At `4096×4096`, `128x128 f4` launches `32×32 = 1024` blocks (saturating all SMs) and overtakes `64x64 f4` (**`7.91 TF/s` vs `6.77 TF/s`**, `17.38 ms` vs `20.31 ms`) due to higher arithmetic intensity and lower global memory traffic.
- **`float4` vectorized loads:** Upgrading from `64x64/4x4` to `64x64 f4` boosts throughput by **~34–78%** across all tested sizes (`5.29 → 7.71 TF/s` at `2048×2048`, `5.05 → 6.77 TF/s` at `4096×4096`).
- **Peak utilization:** `7908.66 GF/s` reaches **~49%** of the RTX 3060 Ti's ~16.2 TF/s theoretical FP32 peak without cuBLAS or Tensor Cores.
- **CPU vs CUDA speedup:** At `4096×4096`, the best CUDA kernel (`17.38 ms`) is **~38.4× faster** than the best CPU kernel (`666.58 ms`).
- **Numerical accuracy:** `0.0e+00` max diff across every tested size.
