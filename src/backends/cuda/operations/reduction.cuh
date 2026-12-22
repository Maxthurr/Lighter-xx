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

        /**
         * @brief Generic atomic reduction using `atomicCAS` for all
         *        Lighter-supported scalar types.
         *
         * @tparam T Target scalar type.
         * @tparam Op Reduction functor providing `operator()(T, T)`.
         * @param address Device pointer to update.
         * @param val Value to combine into `*address`.
         * @param op Reduction combiner.
         */
        template <typename T, typename Op>
        __device__ void atomic_reduce_generic(T* address, T val, Op op)
        {
            if constexpr (sizeof(T) == 4) // INT32, FLOAT32
            {
                auto* addr_as_u32 = reinterpret_cast<unsigned int*>(address);
                unsigned int old = atomicCAS(addr_as_u32, 0u, 0u);
                unsigned int assumed;
                do
                {
                    assumed = old;
                    const T old_val = *reinterpret_cast<const T*>(&assumed);
                    const T updated = op(old_val, val);
                    unsigned int next = 0u;
                    *reinterpret_cast<T*>(&next) = updated;
                    old = atomicCAS(addr_as_u32, assumed, next);
                } while (assumed != old);
            }
            else if constexpr (sizeof(T) == 8) // INT64, FLOAT64
            {
                auto* addr_as_ull =
                    reinterpret_cast<unsigned long long*>(address);
                unsigned long long old = atomicCAS(addr_as_ull, 0ULL, 0ULL);
                unsigned long long assumed;
                do
                {
                    assumed = old;
                    const T old_val = *reinterpret_cast<const T*>(&assumed);
                    const T updated = op(old_val, val);
                    unsigned long long next = 0ULL;
                    *reinterpret_cast<T*>(&next) = updated;
                    old = atomicCAS(addr_as_ull, assumed, next);
                } while (assumed != old);
            }
            else if constexpr (sizeof(T) == 1) // BOOL, INT8, UINT8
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

                    const T updated = op(old_val, val);
                    const unsigned int next_byte = static_cast<unsigned int>(
                        static_cast<std::uint8_t>(updated));
                    const unsigned int next =
                        (assumed & ~mask) | ((next_byte << shift) & mask);
                    old = atomicCAS(base, assumed, next);
                } while (assumed != old);
            }
        }

        /**
         * @brief Reduces values across a warp into lane 0 using
         *        `__shfl_down_sync`.
         */
        template <typename T, typename Op>
        __device__ T warp_reduce(T val, Op op)
        {
            for (int offset = warp_size / 2; offset > 0; offset >>= 1)
            {
                if constexpr (std::is_same_v<T, bool>)
                {
                    const bool other =
                        __shfl_down_sync(0xFFFFFFFFu, val ? 1u : 0u, offset) !=
                        0;
                    val = op(val, other);
                }
                else if constexpr (sizeof(T) < 4)
                {
                    const T other = static_cast<T>(__shfl_down_sync(
                        0xFFFFFFFFu, static_cast<int>(val), offset));
                    val = op(val, other);
                }
                else
                {
                    const T other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
                    val = op(val, other);
                }
            }
            return val;
        }

        /**
         * @brief Reduces values across a thread block into thread 0.
         */
        template <typename T, typename Op>
        __device__ T block_reduce(T val, Op op)
        {
            __shared__ T warp_values[warp_size];

            const unsigned int lane = threadIdx.x % warp_size;
            const unsigned int warp_id = threadIdx.x / warp_size;

            val = warp_reduce(val, op);
            if (lane == 0)
                warp_values[warp_id] = val;

            __syncthreads();

            const unsigned int num_warps =
                (blockDim.x + warp_size - 1) / warp_size;
            val = (threadIdx.x < num_warps) ? warp_values[lane] :
                                              Op::template identity<T>();
            if (warp_id == 0)
                val = warp_reduce(val, op);

            return val;
        }

        template <typename T, typename Op>
        __global__ void
        reduce_scalar_kernel(const T* input, T* output,
                             lighter::detail::OffsetCalculator<2> in_offset_calc,
                             std::size_t in_numel, Op op)
        {
            std::size_t in_idx = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            T acc = Op::template identity<T>();
            for (; in_idx < in_numel; in_idx += stride)
            {
                const auto [out_offset, in_offset] = in_offset_calc(in_idx);
                (void)out_offset;
                acc = op(acc, input[in_offset]);
            }

            acc = block_reduce(acc, op);
            if (threadIdx.x == 0)
                atomic_reduce_generic(output, acc, op);
        }

        template <typename T, typename Op>
        __global__ void reduce_block_per_output_kernel(
            const T* input, T* output,
            lighter::detail::OffsetCalculator<2> out_offset_calc,
            lighter::detail::OffsetCalculator<1> reduce_offset_calc,
            std::size_t out_numel, std::size_t reduce_numel, Op op)
        {
            const std::size_t out_idx = blockIdx.x;
            if (out_idx >= out_numel)
                return;

            const auto [out_offset, in_base_offset] = out_offset_calc(out_idx);

            T acc = Op::template identity<T>();
            for (std::size_t r_idx = threadIdx.x; r_idx < reduce_numel;
                 r_idx += blockDim.x)
            {
                const std::ptrdiff_t in_offset =
                    in_base_offset + reduce_offset_calc(r_idx)[0];
                acc = op(acc, input[in_offset]);
            }

            acc = block_reduce(acc, op);
            if (threadIdx.x == 0)
                output[out_offset] = acc;
        }

        template <typename T, typename Op>
        __global__ void reduce_thread_per_output_kernel(
            const T* input, T* output,
            lighter::detail::OffsetCalculator<2> out_offset_calc,
            lighter::detail::OffsetCalculator<1> reduce_offset_calc,
            std::size_t out_numel, std::size_t reduce_numel, Op op)
        {
            std::size_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            for (; out_idx < out_numel; out_idx += stride)
            {
                const auto [out_offset, in_base_offset] =
                    out_offset_calc(out_idx);

                T acc = Op::template identity<T>();
                for (std::size_t r_idx = 0; r_idx < reduce_numel; ++r_idx)
                {
                    const std::ptrdiff_t in_offset =
                        in_base_offset + reduce_offset_calc(r_idx)[0];
                    acc = op(acc, input[in_offset]);
                }
                output[out_offset] = acc;
            }
        }
    } // namespace detail

    /** @brief Generic CUDA reduction driven by a functor providing
     *         `identity<T>()` and `operator()(T, T)`. */
    template <typename T, typename Op>
    void reduce(const T* input, T* output,
                lighter::detail::OffsetCalculator<2> in_offset_calc,
                lighter::detail::OffsetCalculator<2> out_offset_calc,
                lighter::detail::OffsetCalculator<1> reduce_offset_calc,
                std::size_t in_numel, std::size_t out_numel,
                std::size_t reduce_numel, Op op)
    {
        constexpr unsigned int threads = constants::operation_threads_per_block;

        static_assert(threads % detail::warp_size == 0,
                      "Block size must be a multiple of warp_size (32)");
        static_assert(threads <= detail::warp_size * detail::warp_size,
                      "Block size must not exceed warp_size^2 (1024)");

        if (out_numel == 1)
        {
            const auto block_count = get_block_count(in_numel, threads);
            detail::reduce_scalar_kernel<<<block_count, threads>>>(
                input, output, in_offset_calc, in_numel, op);
        }
        else if (reduce_numel >= detail::block_reduce_min_reduce_numel)
        {
            detail::reduce_block_per_output_kernel<<<out_numel, threads>>>(
                input, output, out_offset_calc, reduce_offset_calc, out_numel,
                reduce_numel, op);
        }
        else
        {
            const auto block_count = get_block_count(out_numel, threads);
            detail::reduce_thread_per_output_kernel<<<block_count, threads>>>(
                input, output, out_offset_calc, reduce_offset_calc, out_numel,
                reduce_numel, op);
        }
    }
} // namespace lighter::cuda
