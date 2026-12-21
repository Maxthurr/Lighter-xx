#pragma once

#include "backends/cuda/constants.cuh"
#include "backends/cuda/utils/device_utils.cuh"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>

namespace lighter::cuda
{
    namespace detail
    {
        inline constexpr std::size_t block_reduce_min_reduce_numel = 64;
        inline constexpr std::size_t warp_size = 32;

        template <typename T>
        __device__ constexpr T combine_sum(T lhs, T rhs) noexcept
        {
            if constexpr (std::is_same_v<T, bool>)
                return lhs || rhs;
            else
                return static_cast<T>(lhs + rhs);
        }

        /**
         * @brief Atomic add operations for Lighter-supported data types
         *
         * @tparam T The target type
         * @param address The pointer addresses to access
         * @param val The value to add at address
         *
         * This function assumed that address is a valid pointer and does not
         * check for overflows
         */
        template <typename T>
        __device__ void atomic_add_generic(T* address, T val)
        {
            if constexpr (std::is_same_v<T, float> ||
                          std::is_same_v<T, double> ||
                          std::is_same_v<T, std::int32_t>)
                atomicAdd(address, val);
            else if constexpr (sizeof(T) == 8) // INT64
            {
                auto* addr_as_ull =
                    reinterpret_cast<unsigned long long*>(address);
                unsigned long long old = atomicCAS(addr_as_ull, 0ULL, 0ULL);
                unsigned long long assumed;
                do
                {
                    assumed = old;
                    const T updated =
                        combine_sum(*reinterpret_cast<const T*>(&assumed), val);
                    unsigned long long next = 0;
                    *reinterpret_cast<T*>(&next) = updated;
                    old = atomicCAS(addr_as_ull, assumed, next);
                } while (assumed != old);
            }
            else if constexpr (sizeof(T) == 1) // BOOL
            {
                const auto addr_val = reinterpret_cast<std::uintptr_t>(address);
                auto* base = reinterpret_cast<unsigned int*>(
                    addr_val & ~std::uintptr_t{3});
                const unsigned int shift = static_cast<unsigned int>(
                    (addr_val & std::uintptr_t{3}) * 8);
                const unsigned int mask = 0xFFu << shift;

                unsigned int old = atomicCAS(base, 0u, 0u);
                unsigned int assumed;
                do
                {
                    assumed = old;
                    const std::uint8_t old_byte =
                        static_cast<std::uint8_t>((assumed >> shift) & 0xFFu);
                    T old_val{};
                    if constexpr (std::is_same_v<T, bool>)
                        old_val = old_byte != 0;
                    else
                        old_val = static_cast<T>(old_byte);

                    const T updated = combine_sum(old_val, val);
                    const unsigned int next_byte = static_cast<unsigned int>(
                        static_cast<std::uint8_t>(updated));
                    const unsigned int next =
                        (assumed & ~mask) | ((next_byte << shift) & mask);
                    old = atomicCAS(base, assumed, next);
                } while (assumed != old);
            }
        }

        /**
         * @brief Gather all the summed values from the warp into lane 0
         *
         * @tparam T Type of the accumulated values
         * @param val The register to accumulate in
         * @return T The reduction result
         */
        template <typename T> __device__ T warp_reduce_sum(T val)
        {
            for (int offset = warp_size / 2; offset > 0; offset >>= 1)
            {
                if constexpr (std::is_same_v<T, bool>)
                {
                    const unsigned int other =
                        __shfl_down_sync(0xFFFFFFFFu, val ? 1u : 0u, offset);
                    val = val || (other != 0);
                }
                else if constexpr (sizeof(T) < 4)
                {
                    const int other = __shfl_down_sync(
                        0xFFFFFFFFu, static_cast<int>(val), offset);
                    val = static_cast<T>(static_cast<int>(val) + other);
                }
                else
                {
                    val = static_cast<T>(
                        val + __shfl_down_sync(0xFFFFFFFFu, val, offset));
                }
            }
            return val;
        }

        /**
         * @brief Perform warp reduction and sychronize every warp in the block.
         * The warp with id 0 is resposible for accumulating the values from the
         * other warps in the block.
         *
         * @tparam T The reduction data type
         * @param val The register to accumulate in
         * @return T The reduction result
         */
        template <typename T> __device__ T block_reduce_sum(T val)
        {
            __shared__ T warp_sums[warp_size];

            const unsigned int lane = threadIdx.x % warp_size;
            const unsigned int warp_id = threadIdx.x / warp_size;

            val = warp_reduce_sum(val);
            if (lane == 0)
                warp_sums[warp_id] = val;

            __syncthreads();

            const unsigned int num_warps =
                (blockDim.x + warp_size - 1) / warp_size;
            val = (threadIdx.x < num_warps) ? warp_sums[lane] : T{};
            if (warp_id == 0)
                val = warp_reduce_sum(val);

            return val;
        }

        template <typename T>
        __global__ void
        sum_scalar_kernel(const T* input, T* output,
                          lighter::detail::OffsetCalculator<2> in_offset_calc,
                          std::size_t in_numel)
        {
            std::size_t in_idx = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            T acc{};
            for (; in_idx < in_numel; in_idx += stride)
            {
                const auto [out_offset, in_offset] = in_offset_calc(in_idx);
                (void)out_offset;
                acc = combine_sum(acc, input[in_offset]);
            }

            acc = block_reduce_sum(acc);
            if (threadIdx.x == 0)
                atomic_add_generic(output, acc);
        }

        template <typename T>
        __global__ void sum_block_per_output_kernel(
            const T* input, T* output,
            lighter::detail::OffsetCalculator<2> out_offset_calc,
            lighter::detail::OffsetCalculator<1> reduce_offset_calc,
            std::size_t out_numel, std::size_t reduce_numel)
        {
            const std::size_t out_idx = blockIdx.x;
            if (out_idx >= out_numel)
                return;

            const auto [out_offset, in_base_offset] = out_offset_calc(out_idx);

            T acc{};
            for (std::size_t r_idx = threadIdx.x; r_idx < reduce_numel;
                 r_idx += blockDim.x)
            {
                const std::ptrdiff_t in_offset =
                    in_base_offset + reduce_offset_calc(r_idx)[0];
                acc = combine_sum(acc, input[in_offset]);
            }

            acc = block_reduce_sum(acc);
            if (threadIdx.x == 0)
                output[out_offset] = acc;
        }

        template <typename T>
        __global__ void sum_thread_per_output_kernel(
            const T* input, T* output,
            lighter::detail::OffsetCalculator<2> out_offset_calc,
            lighter::detail::OffsetCalculator<1> reduce_offset_calc,
            std::size_t out_numel, std::size_t reduce_numel)
        {
            std::size_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            for (; out_idx < out_numel; out_idx += stride)
            {
                const auto [out_offset, in_base_offset] =
                    out_offset_calc(out_idx);

                T acc{};
                for (std::size_t r_idx = 0; r_idx < reduce_numel; ++r_idx)
                {
                    const std::ptrdiff_t in_offset =
                        in_base_offset + reduce_offset_calc(r_idx)[0];
                    acc = combine_sum(acc, input[in_offset]);
                }
                output[out_offset] = acc;
            }
        }
    } // namespace detail

    template <typename T>
    void sum(const T* input, T* output,
             lighter::detail::OffsetCalculator<2> in_offset_calc,
             lighter::detail::OffsetCalculator<2> out_offset_calc,
             lighter::detail::OffsetCalculator<1> reduce_offset_calc,
             std::size_t in_numel, std::size_t out_numel,
             std::size_t reduce_numel)
    {
        constexpr unsigned int threads = constants::operation_threads_per_block;

        static_assert(threads % detail::warp_size == 0,
                      "Block size must be a multiple of warp_size (32)");
        static_assert(threads <= detail::warp_size * detail::warp_size,
                      "Block size must not exceed warp_size^2 (1024)");

        if (out_numel == 1)
        {
            const auto block_count = get_block_count(in_numel, threads);
            detail::sum_scalar_kernel<<<block_count, threads>>>(
                input, output, in_offset_calc, in_numel);
        }
        else if (reduce_numel >= detail::block_reduce_min_reduce_numel)
        {
            detail::sum_block_per_output_kernel<<<out_numel, threads>>>(
                input, output, out_offset_calc, reduce_offset_calc, out_numel,
                reduce_numel);
        }
        else
        {
            const auto block_count = get_block_count(out_numel, threads);
            detail::sum_thread_per_output_kernel<<<block_count, threads>>>(
                input, output, out_offset_calc, reduce_offset_calc, out_numel,
                reduce_numel);
        }
    }
} // namespace lighter::cuda
