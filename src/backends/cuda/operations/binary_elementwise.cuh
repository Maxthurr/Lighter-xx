#pragma once

#include "backends/cuda/constants.cuh"
#include "backends/cuda/utils/device_utils.cuh"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <cuda_runtime.h>

namespace lighter::cuda
{
    namespace detail
    {
        template <typename T, typename Op, typename OutT = T>
        __global__ void
        binary_kernel(const T* lhs, const T* rhs, OutT* output,
                      lighter::detail::OffsetCalculator<3> offset_calculator,
                      std::size_t numel, Op op)
        {
            std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
            std::size_t stride = blockDim.x * gridDim.x;

            for (; index < numel; index += stride)
            {
                // offsets = { result_offset, lhs_offset, rhs_offset }
                const auto offsets = offset_calculator(index);
                output[offsets[0]] = op(lhs[offsets[1]], rhs[offsets[2]]);
            }
        }

        template <typename T, typename Op, typename OutT = T>
        void launch_binary_kernel(
            const T* lhs, const T* rhs, OutT* output,
            lighter::detail::OffsetCalculator<3> offset_calculator,
            std::size_t numel, Op op)
        {
            const auto block_count =
                get_block_count(numel, constants::operation_threads_per_block);
            binary_kernel<<<block_count,
                            constants::operation_threads_per_block>>>(
                lhs, rhs, output, offset_calculator, numel, op);
        }
    } // namespace detail

    template <typename T, typename Op, typename OutT = T>
    void
    binary_elementwise(const T* lhs, const T* rhs, OutT* output,
                       lighter::detail::OffsetCalculator<3> offset_calculator,
                       std::size_t numel, Op op)
    {
        detail::launch_binary_kernel(lhs, rhs, output, offset_calculator, numel,
                                     op);
    }
} // namespace lighter::cuda
