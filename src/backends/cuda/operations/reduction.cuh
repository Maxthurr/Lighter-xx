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
        __global__ void reduce_scalar_kernel(
            const T* input, T* output,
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
        template <typename T, typename Op>
        __device__ bool is_better_pair(T cand_val, std::int64_t cand_idx,
                                       T curr_val, std::int64_t curr_idx, Op op)
        {
            if (cand_idx < 0)
                return false;
            if (curr_idx < 0)
                return true;
            if (op.is_better(cand_val, curr_val))
                return true;
            if (op.is_better(curr_val, cand_val))
                return false;
            // Deterministic tie-break: keep first (lowest) index
            return cand_idx < curr_idx;
        }

        template <typename T, typename Op>
        __device__ void warp_reduce_with_index(T& val, std::int64_t& idx, Op op)
        {
            for (int offset = warp_size / 2; offset > 0; offset >>= 1)
            {
                T other_val{};
                if constexpr (std::is_same_v<T, bool>)
                    other_val = __shfl_down_sync(0xFFFFFFFFu, val ? 1u : 0u,
                                                 offset) != 0;
                else if constexpr (sizeof(T) < 4)
                    other_val = static_cast<T>(__shfl_down_sync(
                        0xFFFFFFFFu, static_cast<int>(val), offset));
                else
                    other_val = __shfl_down_sync(0xFFFFFFFFu, val, offset);

                const std::int64_t other_idx =
                    __shfl_down_sync(0xFFFFFFFFu, idx, offset);

                if (is_better_pair(other_val, other_idx, val, idx, op))
                {
                    val = other_val;
                    idx = other_idx;
                }
            }
        }

        template <typename T, typename Op>
        __device__ void block_reduce_with_index(T& val, std::int64_t& idx,
                                                Op op)
        {
            __shared__ T warp_vals[warp_size];
            __shared__ std::int64_t warp_idxs[warp_size];

            const unsigned int lane = threadIdx.x % warp_size;
            const unsigned int warp_id = threadIdx.x / warp_size;

            warp_reduce_with_index(val, idx, op);
            if (lane == 0)
            {
                warp_vals[warp_id] = val;
                warp_idxs[warp_id] = idx;
            }

            __syncthreads();

            const unsigned int num_warps =
                (blockDim.x + warp_size - 1) / warp_size;
            if (threadIdx.x < num_warps)
            {
                val = warp_vals[lane];
                idx = warp_idxs[lane];
            }
            else
            {
                val = Op::template identity<T>();
                idx = -1;
            }

            if (warp_id == 0)
                warp_reduce_with_index(val, idx, op);
        }

        template <typename T, typename Op, bool WriteValues = true>
        __global__ void reduce_with_index_block_per_output_kernel(
            const T* input, T* values, std::int64_t* indices,
            lighter::detail::OffsetCalculator<2> out_offset_calc,
            lighter::detail::OffsetCalculator<1> reduce_offset_calc,
            std::size_t out_numel, std::size_t reduce_numel, Op op)
        {
            const std::size_t out_idx = blockIdx.x;
            if (out_idx >= out_numel)
                return;

            const auto [out_offset, in_base_offset] = out_offset_calc(out_idx);

            T best_val = Op::template identity<T>();
            std::int64_t best_idx = -1;
            for (std::size_t r_idx = threadIdx.x; r_idx < reduce_numel;
                 r_idx += blockDim.x)
            {
                const T candidate =
                    input[in_base_offset + reduce_offset_calc(r_idx)[0]];
                const std::int64_t cand_idx = static_cast<std::int64_t>(r_idx);
                if (is_better_pair(candidate, cand_idx, best_val, best_idx, op))
                {
                    best_val = candidate;
                    best_idx = cand_idx;
                }
            }

            block_reduce_with_index(best_val, best_idx, op);
            if (threadIdx.x == 0)
            {
                if constexpr (WriteValues)
                    values[out_offset] = best_val;
                indices[out_offset] = best_idx;
            }
        }

        template <typename T, typename Op, bool WriteValues = true>
        __global__ void reduce_with_index_thread_per_output_kernel(
            const T* input, T* values, std::int64_t* indices,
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

                T best_val = input[in_base_offset + reduce_offset_calc(0)[0]];
                std::int64_t best_idx = 0;
                for (std::size_t r_idx = 1; r_idx < reduce_numel; ++r_idx)
                {
                    const T candidate =
                        input[in_base_offset + reduce_offset_calc(r_idx)[0]];
                    if (op.is_better(candidate, best_val))
                    {
                        best_val = candidate;
                        best_idx = static_cast<std::int64_t>(r_idx);
                    }
                }

                if constexpr (WriteValues)
                    values[out_offset] = best_val;
                indices[out_offset] = best_idx;
            }
        }

        template <typename T>
        __global__ void scatter_dim_grad_kernel(
            const T* grad, const std::int64_t* indices, T* output,
            lighter::detail::OffsetCalculator<2> out_offset_calc,
            std::ptrdiff_t dim_stride, std::size_t out_numel)
        {
            std::size_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            for (; out_idx < out_numel; out_idx += stride)
            {
                const auto [grad_offset, in_base_offset] =
                    out_offset_calc(out_idx);
                const std::ptrdiff_t idx =
                    static_cast<std::ptrdiff_t>(indices[grad_offset]);
                output[in_base_offset + idx * dim_stride] = grad[grad_offset];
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

    /** @brief Single-dimension CUDA extremum reduction writing
     *         first-occurrence `int64` indices and, when @p WriteValues is
     *         `true`, the extremum values. */
    template <typename T, typename Op, bool WriteValues = true>
    void
    reduce_with_index(const T* input, T* values, std::int64_t* indices,
                      lighter::detail::OffsetCalculator<2> out_offset_calc,
                      lighter::detail::OffsetCalculator<1> reduce_offset_calc,
                      std::size_t out_numel, std::size_t reduce_numel, Op op)
    {
        constexpr unsigned int threads = constants::operation_threads_per_block;

        if (reduce_numel >= detail::block_reduce_min_reduce_numel)
        {
            detail::reduce_with_index_block_per_output_kernel<T, Op,
                                                              WriteValues>
                <<<out_numel, threads>>>(input, values, indices,
                                         out_offset_calc, reduce_offset_calc,
                                         out_numel, reduce_numel, op);
        }
        else
        {
            const auto block_count = get_block_count(out_numel, threads);
            detail::reduce_with_index_thread_per_output_kernel<T, Op,
                                                               WriteValues>
                <<<block_count, threads>>>(input, values, indices,
                                           out_offset_calc, reduce_offset_calc,
                                           out_numel, reduce_numel, op);
        }
    }

    /** @brief Scatters `grad` into `output` at `indices` along a single
     *         dimension. */
    template <typename T>
    void scatter_dim_grad(const T* grad, const std::int64_t* indices, T* output,
                          lighter::detail::OffsetCalculator<2> out_offset_calc,
                          std::ptrdiff_t dim_stride, std::size_t out_numel)
    {
        constexpr unsigned int threads = constants::operation_threads_per_block;
        const auto block_count = get_block_count(out_numel, threads);
        detail::scatter_dim_grad_kernel<<<block_count, threads>>>(
            grad, indices, output, out_offset_calc, dim_stride, out_numel);
    }
} // namespace lighter::cuda
