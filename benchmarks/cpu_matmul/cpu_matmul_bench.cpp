#include "backends/cpu/operations/matmul.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
    using Clock = std::chrono::steady_clock;

    struct Config
    {
        std::size_t min_size = 256;
        std::size_t max_size = 2048;
        std::size_t step = 0; // 0 => double each size
        int warmup = 1;
        int iters = 3;
        std::uint32_t seed = 42;
    };

    struct Timing
    {
        double avg_ms = 0.0;
        double min_ms = 0.0;
        double max_ms = 0.0;
    };

    void print_usage(const char* prog)
    {
        std::cout
            << "Usage: " << prog << " [options]\n"
            << "Options:\n"
            << "  --min <size>     Minimum square matrix size (default: 256)\n"
            << "  --max <size>     Maximum square matrix size (default: 2048)\n"
            << "  --step <size>    Linear size increment (default: double each "
               "step)\n"
            << "  --iters <n>      Timed iterations to average per size "
               "(default: 3)\n"
            << "  --warmup <n>     Warmup iterations per size (default: 1)\n"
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
                std::string(flag) + (allow_zero ? " must be >= 0" : " must be > 0"));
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
    Timing measure(Fn&& fn, int warmup, int iters)
    {
        for (int i = 0; i < warmup; ++i)
            fn();

        double total_ms = 0.0;
        double min_ms = std::numeric_limits<double>::max();
        double max_ms = 0.0;

        for (int i = 0; i < iters; ++i)
        {
            const auto start = Clock::now();
            fn();
            const auto end = Clock::now();
            const double ms =
                std::chrono::duration<double, std::milli>(end - start).count();
            total_ms += ms;
            min_ms = std::min(min_ms, ms);
            max_ms = std::max(max_ms, ms);
        }

        return {total_ms / static_cast<double>(iters), min_ms, max_ms};
    }

    void bench_size(std::size_t n, const Config& cfg)
    {
        std::mt19937 rng(cfg.seed);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        std::vector<float> a(n * n);
        std::vector<float> b(n * n);
        for (float& v : a)
            v = dist(rng);
        for (float& v : b)
            v = dist(rng);

        std::vector<float> c_basic(n * n, 0.0f);
        std::vector<float> c_reg4(n * n, 0.0f);
        std::vector<float> c_reg6(n * n, 0.0f);

        const Timing basic = measure(
            [&] {
                lighter::cpu::matmul_2d_ikj(a.data(), b.data(), c_basic.data(),
                                            n, n, n);
            },
            cfg.warmup, cfg.iters);

        const Timing reg4 = measure(
            [&] {
                lighter::cpu::matmul_2d_regblocked(a.data(), b.data(),
                                                   c_reg4.data(), n, n, n);
            },
            cfg.warmup, cfg.iters);

        const Timing reg6 = measure(
            [&] {
                lighter::cpu::matmul_2d_packed_6x16_avx2(a.data(), b.data(),
                                                         c_reg6.data(), n, n,
                                                         n);
            },
            cfg.warmup, cfg.iters);

        float max_diff = 0.0f;
        for (std::size_t i = 0; i < n * n; ++i)
        {
            max_diff = std::max(max_diff, std::abs(c_basic[i] - c_reg4[i]));
            max_diff = std::max(max_diff, std::abs(c_basic[i] - c_reg6[i]));
        }

        const double flops = 2.0 * static_cast<double>(n) *
                             static_cast<double>(n) * static_cast<double>(n);
        const double basic_gflops = flops / (basic.avg_ms * 1e6);
        const double reg4_gflops = flops / (reg4.avg_ms * 1e6);
        const double reg6_gflops = flops / (reg6.avg_ms * 1e6);
        const double speedup = basic.avg_ms / reg6.avg_ms;

        std::cout << std::setw(5) << n << "x" << std::setw(5) << std::left << n
                  << std::right << std::fixed << std::setprecision(2)
                  << " | " << std::setw(7) << basic.avg_ms << " ms ("
                  << std::setw(6) << basic_gflops << ")"
                  << " | " << std::setw(7) << reg4.avg_ms << " ms ("
                  << std::setw(6) << reg4_gflops << ")"
                  << " | " << std::setw(7) << reg6.avg_ms << " ms ("
                  << std::setw(6) << reg6_gflops << ")"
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

    std::cout << "Config: min=" << cfg.min_size << ", max=" << cfg.max_size
              << ", step=" << (cfg.step == 0 ? "x2" : std::to_string(cfg.step))
              << ", iters=" << cfg.iters << ", warmup=" << cfg.warmup
              << ", seed=" << cfg.seed << "\n\n";

    std::cout << "Size        | i-k-j (GF/s)        | regblock 4x16 (GF/s)"
                 "| pkd 6x16 avx2 (GF/s)| Pkd/IKJ | Max diff\n";
    std::cout << "------------+---------------------+---------------------"
                 "+---------------------+---------+---------\n";

    for (const std::size_t n : make_sizes(cfg))
        bench_size(n, cfg);

    return 0;
}
