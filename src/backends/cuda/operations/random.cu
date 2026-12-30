#include "backends/cuda/constants.cuh"
#include "backends/cuda/operations/random.cuh"
#include "backends/cuda/utils/device_utils.cuh"
#include "backends/random.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <lighter/core/dtype.hpp>
#include <stdexcept>

namespace lighter::random::cuda
{
    namespace
    {
        __global__ void fill_uniform_f32_kernel(float* dst, std::size_t count,
                                                std::size_t num_blocks,
                                                float low, float range,
                                                std::uint64_t seed,
                                                std::uint64_t offset)
        {
            constexpr std::size_t elems = elements_per_block<float>();
            const Uint32x2 key = make_key(seed);

            std::size_t block_idx =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t grid_stride =
                static_cast<std::size_t>(blockDim.x) * gridDim.x;

            for (; block_idx < num_blocks; block_idx += grid_stride)
            {
                const Uint32x4 r =
                    philox4x32_10(make_counter(offset + block_idx), key);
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
        }

        __global__ void fill_uniform_f64_kernel(double* dst, std::size_t count,
                                                std::size_t num_blocks,
                                                double low, double range,
                                                std::uint64_t seed,
                                                std::uint64_t offset)
        {
            constexpr std::size_t elems = elements_per_block<double>();
            const Uint32x2 key = make_key(seed);

            std::size_t block_idx =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t grid_stride =
                static_cast<std::size_t>(blockDim.x) * gridDim.x;

            for (; block_idx < num_blocks; block_idx += grid_stride)
            {
                const Uint32x4 r =
                    philox4x32_10(make_counter(offset + block_idx), key);
                const std::size_t base = block_idx * elems;

                if (base + 0 < count)
                    dst[base + 0] = low + range * uniform_double(r.x, r.y);
                if (base + 1 < count)
                    dst[base + 1] = low + range * uniform_double(r.z, r.w);
            }
        }

        __global__ void fill_normal_f32_kernel(float* dst, std::size_t count,
                                               std::size_t num_blocks,
                                               float mean, float std,
                                               std::uint64_t seed,
                                               std::uint64_t offset)
        {
            constexpr std::size_t elems = elements_per_block<float>();
            const Uint32x2 key = make_key(seed);

            std::size_t block_idx =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t grid_stride =
                static_cast<std::size_t>(blockDim.x) * gridDim.x;

            for (; block_idx < num_blocks; block_idx += grid_stride)
            {
                const Uint32x4 r =
                    philox4x32_10(make_counter(offset + block_idx), key);
                const std::size_t base = block_idx * elems;

                const auto p0 =
                    box_muller(uniform_open_float(r.x), uniform_float(r.y));
                const auto p1 =
                    box_muller(uniform_open_float(r.z), uniform_float(r.w));

                if (base + 0 < count)
                    dst[base + 0] = mean + std * p0.first;
                if (base + 1 < count)
                    dst[base + 1] = mean + std * p0.second;
                if (base + 2 < count)
                    dst[base + 2] = mean + std * p1.first;
                if (base + 3 < count)
                    dst[base + 3] = mean + std * p1.second;
            }
        }

        __global__ void fill_normal_f64_kernel(double* dst, std::size_t count,
                                               std::size_t num_blocks,
                                               double mean, double std,
                                               std::uint64_t seed,
                                               std::uint64_t offset)
        {
            constexpr std::size_t elems = elements_per_block<double>();
            const Uint32x2 key = make_key(seed);

            std::size_t block_idx =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t grid_stride =
                static_cast<std::size_t>(blockDim.x) * gridDim.x;

            for (; block_idx < num_blocks; block_idx += grid_stride)
            {
                const Uint32x4 r =
                    philox4x32_10(make_counter(offset + block_idx), key);
                const std::size_t base = block_idx * elems;

                const auto p = box_muller(uniform_open_double(r.x, r.y),
                                          uniform_double(r.z, r.w));

                if (base + 0 < count)
                    dst[base + 0] = mean + std * p.first;
                if (base + 1 < count)
                    dst[base + 1] = mean + std * p.second;
            }
        }
    } // namespace

    void fill_uniform(void* dst, DType dtype, std::size_t count, double low,
                      double high, std::uint64_t seed, std::uint64_t offset)
    {
        if (count == 0)
            return;

        const double range = high - low;
        constexpr unsigned int threads =
            lighter::cuda::constants::operation_threads_per_block;

        switch (dtype)
        {
        case DType::FLOAT32: {
            constexpr std::size_t elems = elements_per_block<float>();
            const std::size_t num_blocks = (count + elems - 1) / elems;
            const auto blocks = static_cast<unsigned int>(
                lighter::cuda::get_block_count(num_blocks, threads));

            fill_uniform_f32_kernel<<<blocks, threads>>>(
                static_cast<float*>(dst), count, num_blocks,
                static_cast<float>(low), static_cast<float>(range), seed,
                offset);
            lighter::cuda::check_cuda_error(
                cudaGetLastError(), "Failed to launch uniform float32 kernel");
            return;
        }
        case DType::FLOAT64: {
            constexpr std::size_t elems = elements_per_block<double>();
            const std::size_t num_blocks = (count + elems - 1) / elems;
            const auto blocks = static_cast<unsigned int>(
                lighter::cuda::get_block_count(num_blocks, threads));

            fill_uniform_f64_kernel<<<blocks, threads>>>(
                static_cast<double*>(dst), count, num_blocks, low, range, seed,
                offset);
            lighter::cuda::check_cuda_error(
                cudaGetLastError(), "Failed to launch uniform float64 kernel");
            return;
        }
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

        constexpr unsigned int threads =
            lighter::cuda::constants::operation_threads_per_block;

        switch (dtype)
        {
        case DType::FLOAT32: {
            constexpr std::size_t elems = elements_per_block<float>();
            const std::size_t num_blocks = (count + elems - 1) / elems;
            const auto blocks = static_cast<unsigned int>(
                lighter::cuda::get_block_count(num_blocks, threads));

            fill_normal_f32_kernel<<<blocks, threads>>>(
                static_cast<float*>(dst), count, num_blocks,
                static_cast<float>(mean), static_cast<float>(std), seed,
                offset);
            lighter::cuda::check_cuda_error(
                cudaGetLastError(), "Failed to launch normal float32 kernel");
            return;
        }
        case DType::FLOAT64: {
            constexpr std::size_t elems = elements_per_block<double>();
            const std::size_t num_blocks = (count + elems - 1) / elems;
            const auto blocks = static_cast<unsigned int>(
                lighter::cuda::get_block_count(num_blocks, threads));

            fill_normal_f64_kernel<<<blocks, threads>>>(
                static_cast<double*>(dst), count, num_blocks, mean, std, seed,
                offset);
            lighter::cuda::check_cuda_error(
                cudaGetLastError(), "Failed to launch normal float64 kernel");
            return;
        }
        default:
            throw std::invalid_argument(
                "normal_: only supports FLOAT32 and FLOAT64 tensors");
        }
    }
} // namespace lighter::random::cuda
