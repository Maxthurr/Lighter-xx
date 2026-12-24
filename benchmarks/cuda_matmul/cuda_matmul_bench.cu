#include "backends/cuda/operations/matmul.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    void cuda_check(cudaError_t err, const char* expr)
    {
        if (err != cudaSuccess)
            throw std::runtime_error(std::string(expr) + " failed: " +
                                     cudaGetErrorString(err));
    }

#define CUDA_CHECK(expr) cuda_check((expr), #expr)

    struct Config
    {
        std::size_t min_size = 256;
        std::size_t max_size = 4096;
        std::size_t step = 0; // 0 => double each size
        int warmup = 2;
        int iters = 5;
        std::uint32_t seed = 42;
    };

    void print_usage(const char* prog)
    {
        std::cout
            << "Usage: " << prog << " [options]\n"
            << "Options:\n"
            << "  --min <size>     Minimum square matrix size (default: 256)\n"
            << "  --max <size>     Maximum square matrix size (default: 4096)\n"
            << "  --step <size>    Linear size increment (default: double each "
               "step)\n"
            << "  --iters <n>      Timed iterations to average per size "
               "(default: 5)\n"
            << "  --warmup <n>     Warmup iterations per size (default: 2)\n"
            << "  --seed <n>       RNG seed (default: 42)\n"
            << "  -h, --help       Show this help message\n";
    }

    std::size_t parse_size(std::string_view flag, const char* value)
    {
        const long long v = std::stoll(value);
        if (v <= 0)
            throw std::invalid_argument(std::string(flag) + " must be > 0");
        return static_cast<std::size_t>(v);
    }

    int parse_int(std::string_view flag, const char* value, bool allow_zero)
    {
        const int v = std::stoi(value);
        if (allow_zero ? (v < 0) : (v <= 0))
            throw std::invalid_argument(
                std::string(flag) +
                (allow_zero ? " must be >= 0" : " must be > 0"));
        return v;
    }

    Config parse_args(int argc, char** argv)
    {
        Config cfg;
        for (int i = 1; i < argc; ++i)
        {
            const std::string_view arg = argv[i];
            if (arg == "-h" || arg == "--help")
            {
                print_usage(argv[0]);
                std::exit(0);
            }
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for " +
                                            std::string(arg));

            const char* val = argv[++i];
            if (arg == "--min")
                cfg.min_size = parse_size(arg, val);
            else if (arg == "--max")
                cfg.max_size = parse_size(arg, val);
            else if (arg == "--step")
                cfg.step = parse_size(arg, val);
            else if (arg == "--iters")
                cfg.iters = parse_int(arg, val, /*allow_zero=*/false);
            else if (arg == "--warmup")
                cfg.warmup = parse_int(arg, val, /*allow_zero=*/true);
            else if (arg == "--seed")
                cfg.seed = static_cast<std::uint32_t>(std::stoul(val));
            else
                throw std::invalid_argument("Unknown option: " +
                                            std::string(arg));
        }

        if (cfg.min_size > cfg.max_size)
            throw std::invalid_argument("--min must be <= --max");

        return cfg;
    }

    template <typename Fn>
    double measure_gpu_ms(Fn&& fn, int warmup, int iters)
    {
        for (int i = 0; i < warmup; ++i)
            fn();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t start{};
        cudaEvent_t stop{};
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i)
            fn();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaGetLastError());

        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        return static_cast<double>(total_ms) / static_cast<double>(iters);
    }

    void bench_size(std::size_t n, const Config& cfg)
    {
        std::mt19937 rng(cfg.seed);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        const std::size_t count = n * n;
        const std::size_t bytes = count * sizeof(float);

        std::vector<float> h_a(count);
        std::vector<float> h_b(count);
        for (float& v : h_a)
            v = dist(rng);
        for (float& v : h_b)
            v = dist(rng);

        float* d_a = nullptr;
        float* d_b = nullptr;
        float* d_c_naive = nullptr;
        float* d_c_t16 = nullptr;
        float* d_c_reg64 = nullptr;
        float* d_c_reg64_f4 = nullptr;
        float* d_c_reg128_f4 = nullptr;

        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));
        CUDA_CHECK(cudaMalloc(&d_c_naive, bytes));
        CUDA_CHECK(cudaMalloc(&d_c_t16, bytes));
        CUDA_CHECK(cudaMalloc(&d_c_reg64, bytes));
        CUDA_CHECK(cudaMalloc(&d_c_reg64_f4, bytes));
        CUDA_CHECK(cudaMalloc(&d_c_reg128_f4, bytes));

        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

        const dim3 block16(16, 16);
        const dim3 grid16(
            (static_cast<unsigned int>(n) + block16.x - 1) / block16.x,
            (static_cast<unsigned int>(n) + block16.y - 1) / block16.y);

        constexpr unsigned int BM1 = 64, BN1 = 64, BK1 = 16, TM1 = 4, TN1 = 4;
        const dim3 block_reg64(BN1 / TN1, BM1 / TM1);
        const dim3 grid_reg64((static_cast<unsigned int>(n) + BN1 - 1) / BN1,
                              (static_cast<unsigned int>(n) + BM1 - 1) / BM1);

        constexpr unsigned int BM2 = 128, BN2 = 128, BK2 = 8, TM2 = 8, TN2 = 8;
        const dim3 block_reg128(BN2 / TN2, BM2 / TM2);
        const dim3 grid_reg128((static_cast<unsigned int>(n) + BN2 - 1) / BN2,
                               (static_cast<unsigned int>(n) + BM2 - 1) / BM2);

        const double naive_ms = measure_gpu_ms(
            [&] {
                lighter::cuda::detail::matmul_ikj<<<grid16, block16>>>(
                    d_a, d_b, d_c_naive, n, n, n);
            },
            cfg.warmup, cfg.iters);

        const double t16_ms = measure_gpu_ms(
            [&] {
                lighter::cuda::detail::matmul_tiled<float, 16>
                    <<<grid16, block16>>>(d_a, d_b, d_c_t16, n, n, n);
            },
            cfg.warmup, cfg.iters);

        const double reg64_ms = measure_gpu_ms(
            [&] {
                lighter::cuda::detail::matmul_register_tiled<float, BM1, BN1,
                                                             BK1, TM1, TN1>
                    <<<grid_reg64, block_reg64>>>(d_a, d_b, d_c_reg64, n, n, n);
            },
            cfg.warmup, cfg.iters);

        const double reg64_f4_ms = measure_gpu_ms(
            [&] {
                lighter::cuda::detail::matmul_register_tiled_float4<
                    BM1, BN1, BK1, TM1, TN1>
                    <<<grid_reg64, block_reg64>>>(d_a, d_b, d_c_reg64_f4, n, n,
                                                  n);
            },
            cfg.warmup, cfg.iters);

        const double reg128_f4_ms = measure_gpu_ms(
            [&] {
                lighter::cuda::detail::matmul_register_tiled_float4<
                    BM2, BN2, BK2, TM2, TN2>
                    <<<grid_reg128, block_reg128>>>(d_a, d_b, d_c_reg128_f4, n,
                                                    n, n);
            },
            cfg.warmup, cfg.iters);

        std::vector<float> h_naive(count);
        std::vector<float> h_reg64_f4(count);
        std::vector<float> h_reg128_f4(count);
        CUDA_CHECK(
            cudaMemcpy(h_naive.data(), d_c_naive, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_reg64_f4.data(), d_c_reg64_f4, bytes,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_reg128_f4.data(), d_c_reg128_f4, bytes,
                              cudaMemcpyDeviceToHost));

        float max_diff = 0.0f;
        for (std::size_t i = 0; i < count; ++i)
        {
            max_diff =
                std::max(max_diff, std::abs(h_naive[i] - h_reg64_f4[i]));
            max_diff =
                std::max(max_diff, std::abs(h_naive[i] - h_reg128_f4[i]));
        }

        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_c_naive));
        CUDA_CHECK(cudaFree(d_c_t16));
        CUDA_CHECK(cudaFree(d_c_reg64));
        CUDA_CHECK(cudaFree(d_c_reg64_f4));
        CUDA_CHECK(cudaFree(d_c_reg128_f4));

        const double flops = 2.0 * static_cast<double>(n) *
                             static_cast<double>(n) * static_cast<double>(n);
        const double t16_gflops = flops / (t16_ms * 1e6);
        const double reg64_gflops = flops / (reg64_ms * 1e6);
        const double reg64_f4_gflops = flops / (reg64_f4_ms * 1e6);
        const double reg128_f4_gflops = flops / (reg128_f4_ms * 1e6);
        const double speedup = naive_ms / std::min(reg64_f4_ms, reg128_f4_ms);

        std::cout << std::setw(5) << n << "x" << std::setw(5) << std::left << n
                  << std::right << std::fixed << std::setprecision(2)
                  << " | " << std::setw(6) << t16_ms << " (" << std::setw(7)
                  << t16_gflops << ")"
                  << " | " << std::setw(6) << reg64_ms << " (" << std::setw(7)
                  << reg64_gflops << ")"
                  << " | " << std::setw(6) << reg64_f4_ms << " ("
                  << std::setw(7) << reg64_f4_gflops << ")"
                  << " | " << std::setw(6) << reg128_f4_ms << " ("
                  << std::setw(7) << reg128_f4_gflops << ")"
                  << " | " << std::setw(5) << speedup << "x"
                  << " | " << std::scientific << std::setprecision(1) << max_diff
                  << "\n";
    }

    std::vector<std::size_t> make_sizes(const Config& cfg)
    {
        std::vector<std::size_t> sizes;
        for (std::size_t n = cfg.min_size; n <= cfg.max_size;)
        {
            sizes.push_back(n);
            const std::size_t next = cfg.step == 0 ? n * 2 : n + cfg.step;
            if (next <= n)
                break;
            n = next;
        }
        return sizes;
    }
} // namespace

int main(int argc, char** argv)
{
    Config cfg;
    try
    {
        cfg = parse_args(argc, argv);
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << "\n";
        print_usage(argv[0]);
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Config: min=" << cfg.min_size << ", max=" << cfg.max_size
              << ", step=" << (cfg.step == 0 ? "x2" : std::to_string(cfg.step))
              << ", iters=" << cfg.iters << ", warmup=" << cfg.warmup
              << ", seed=" << cfg.seed << "\n\n";

    std::cout << "Size        | tiled16 ms (GF/s) | 64x64/4x4 (GF/s)  "
                 "| 64x64 f4 (GF/s)   | 128x128 f4 (GF/s) | Best/N | Max diff\n";
    std::cout << "------------+-------------------+-------------------"
                 "+-------------------+-------------------+--------+---------\n";

    for (const std::size_t n : make_sizes(cfg))
        bench_size(n, cfg);

    return 0;
}
