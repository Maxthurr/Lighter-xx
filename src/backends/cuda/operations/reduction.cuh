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
        template <typename T>
        __device__ void atomic_add_generic(T* address, T val)
        {
            if constexpr (std::is_same_v<T, float> ||
                          std::is_same_v<T, double> ||
                          std::is_same_v<T, std::int32_t>)
                atomicAdd(address, val);
            else if constexpr (sizeof(T) == 8)
            {
                auto* addr_as_ull =
                    reinterpret_cast<unsigned long long*>(address);
                unsigned long long old = *addr_as_ull;
                unsigned long long assumed;
                do
                {
                    assumed = old;
                    const T updated = static_cast<T>(
                        *reinterpret_cast<const T*>(&assumed) + val);
                    unsigned long long next = 0;
                    *reinterpret_cast<T*>(&next) = updated;
                    old = atomicCAS(addr_as_ull, assumed, next);
                } while (assumed != old);
            }
            else if constexpr (sizeof(T) == 1)
            {
                const auto addr_val = reinterpret_cast<std::uintptr_t>(address);
                auto* base = reinterpret_cast<unsigned int*>(
                    addr_val & ~std::uintptr_t{3});
                const unsigned int shift = static_cast<unsigned int>(
                    (addr_val & std::uintptr_t{3}) * 8);
                const unsigned int mask = 0xFFu << shift;

                unsigned int old = *base;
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

                    T updated{};
                    if constexpr (std::is_same_v<T, bool>)
                        updated = old_val || val;
                    else
                        updated = static_cast<T>(old_val + val);

                    const unsigned int next_byte = static_cast<unsigned int>(
                        static_cast<std::uint8_t>(updated));
                    const unsigned int next =
                        (assumed & ~mask) | ((next_byte << shift) & mask);
                    old = atomicCAS(base, assumed, next);
                } while (assumed != old);
            }
        }

        template <typename T>
        __global__ void
        sum_kernel(const T* input, T* output,
                   lighter::detail::OffsetCalculator<2> offset_calc,
                   std::size_t in_numel)
        {
            std::size_t in_idx = blockIdx.x * blockDim.x + threadIdx.x;
            std::size_t stride = blockDim.x * gridDim.x;

            for (; in_idx < in_numel; in_idx += stride)
            {
                const auto [out_offset, in_offset] = offset_calc(in_idx);
                atomic_add_generic(&output[out_offset], input[in_offset]);
            }
        }

        template <typename T>
        void launch_sum_kernel(const T* input, T* output,
                               lighter::detail::OffsetCalculator<2> offset_calc,
                               std::size_t in_numel)
        {
            const auto block_count = get_block_count(
                in_numel, constants::operation_threads_per_block);
            sum_kernel<<<block_count, constants::operation_threads_per_block>>>(
                input, output, offset_calc, in_numel);
        }
    } // namespace detail

    template <typename T>
    void sum(const T* input, T* output,
             lighter::detail::OffsetCalculator<2> offset_calc,
             std::size_t in_numel)
    {
        detail::launch_sum_kernel(input, output, offset_calc, in_numel);
    }
} // namespace lighter::cuda
