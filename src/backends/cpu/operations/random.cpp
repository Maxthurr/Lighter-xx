#include "backends/cpu/operations/random.hpp"

#include "backends/cpu/constants.hpp"
#include "backends/random.hpp"

#include <cstddef>
#include <cstdint>
#include <lighter/core/dtype.hpp>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

namespace lighter::random::cpu
{
    namespace
    {
        void fill_uniform_f32(float* dst, std::size_t count, float low,
                              float range, std::uint64_t seed,
                              std::uint64_t offset)
        {
            constexpr std::size_t elems = elements_per_block<float>();
            const std::size_t num_blocks = (count + elems - 1) / elems;
            const Uint32x2 key = make_key(seed);

            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(
                    0, num_blocks,
                    lighter::cpu::constants::random_block_grain_size),
                [=](const tbb::blocked_range<std::size_t>& range_idx) {
                    for (std::size_t block_idx = range_idx.begin();
                         block_idx < range_idx.end(); ++block_idx)
                    {
                        const Uint32x4 r = philox4x32_10(
                            make_counter(offset + block_idx), key);
                        const std::size_t base = block_idx * elems;

                        if (base + 0 < count)
                            dst[base + 0] = low + range * uniform_float(r.x);
                        if (base + 1 < count)
                            dst[base + 1] = low + range * uniform_float(r.y);
                        if (base + 2 < count)
                            dst[base + 2] = low + range * uniform_float(r.z);
                        if (base + 3 < count)
                            dst[base + 3] = low + range * uniform_float(r.w);
                    }
                });
        }

        void fill_uniform_f64(double* dst, std::size_t count, double low,
                              double range, std::uint64_t seed,
                              std::uint64_t offset)
        {
            constexpr std::size_t elems = elements_per_block<double>();
            const std::size_t num_blocks = (count + elems - 1) / elems;
            const Uint32x2 key = make_key(seed);

            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(
                    0, num_blocks,
                    lighter::cpu::constants::random_block_grain_size),
                [=](const tbb::blocked_range<std::size_t>& range_idx) {
                    for (std::size_t block_idx = range_idx.begin();
                         block_idx < range_idx.end(); ++block_idx)
                    {
                        const Uint32x4 r = philox4x32_10(
                            make_counter(offset + block_idx), key);
                        const std::size_t base = block_idx * elems;

                        if (base + 0 < count)
                            dst[base + 0] =
                                low + range * uniform_double(r.x, r.y);
                        if (base + 1 < count)
                            dst[base + 1] =
                                low + range * uniform_double(r.z, r.w);
                    }
                });
        }

        void fill_normal_f32(float* dst, std::size_t count, float mean,
                             float std, std::uint64_t seed,
                             std::uint64_t offset)
        {
            constexpr std::size_t elems = elements_per_block<float>();
            const std::size_t num_blocks = (count + elems - 1) / elems;
            const Uint32x2 key = make_key(seed);

            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(
                    0, num_blocks,
                    lighter::cpu::constants::random_block_grain_size),
                [=](const tbb::blocked_range<std::size_t>& range_idx) {
                    for (std::size_t block_idx = range_idx.begin();
                         block_idx < range_idx.end(); ++block_idx)
                    {
                        const Uint32x4 r = philox4x32_10(
                            make_counter(offset + block_idx), key);
                        const std::size_t base = block_idx * elems;

                        const auto p0 = box_muller(uniform_open_float(r.x),
                                                   uniform_float(r.y));
                        const auto p1 = box_muller(uniform_open_float(r.z),
                                                   uniform_float(r.w));

                        if (base + 0 < count)
                            dst[base + 0] = mean + std * p0.first;
                        if (base + 1 < count)
                            dst[base + 1] = mean + std * p0.second;
                        if (base + 2 < count)
                            dst[base + 2] = mean + std * p1.first;
                        if (base + 3 < count)
                            dst[base + 3] = mean + std * p1.second;
                    }
                });
        }

        void fill_normal_f64(double* dst, std::size_t count, double mean,
                             double std, std::uint64_t seed,
                             std::uint64_t offset)
        {
            constexpr std::size_t elems = elements_per_block<double>();
            const std::size_t num_blocks = (count + elems - 1) / elems;
            const Uint32x2 key = make_key(seed);

            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(
                    0, num_blocks,
                    lighter::cpu::constants::random_block_grain_size),
                [=](const tbb::blocked_range<std::size_t>& range_idx) {
                    for (std::size_t block_idx = range_idx.begin();
                         block_idx < range_idx.end(); ++block_idx)
                    {
                        const Uint32x4 r = philox4x32_10(
                            make_counter(offset + block_idx), key);
                        const std::size_t base = block_idx * elems;

                        const auto p = box_muller(uniform_open_double(r.x, r.y),
                                                  uniform_double(r.z, r.w));

                        if (base + 0 < count)
                            dst[base + 0] = mean + std * p.first;
                        if (base + 1 < count)
                            dst[base + 1] = mean + std * p.second;
                    }
                });
        }
    } // namespace

    void fill_uniform(void* dst, DType dtype, std::size_t count, double low,
                      double high, std::uint64_t seed, std::uint64_t offset)
    {
        if (count == 0)
            return;

        const double range = high - low;
        switch (dtype)
        {
        case DType::FLOAT32:
            fill_uniform_f32(static_cast<float*>(dst), count,
                             static_cast<float>(low), static_cast<float>(range),
                             seed, offset);
            return;
        case DType::FLOAT64:
            fill_uniform_f64(static_cast<double*>(dst), count, low, range, seed,
                             offset);
            return;
        default:
            throw std::invalid_argument(
                "uniform_: only supports FLOAT32 and FLOAT64 tensors");
        }
    }

    void fill_normal(void* dst, DType dtype, std::size_t count, double mean,
                     double std, std::uint64_t seed, std::uint64_t offset)
    {
        if (count == 0)
            return;

        switch (dtype)
        {
        case DType::FLOAT32:
            fill_normal_f32(static_cast<float*>(dst), count,
                            static_cast<float>(mean), static_cast<float>(std),
                            seed, offset);
            return;
        case DType::FLOAT64:
            fill_normal_f64(static_cast<double*>(dst), count, mean, std, seed,
                            offset);
            return;
        default:
            throw std::invalid_argument(
                "normal_: only supports FLOAT32 and FLOAT64 tensors");
        }
    }
} // namespace lighter::random::cpu
