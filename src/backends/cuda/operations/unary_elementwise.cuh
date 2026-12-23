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
        template <typename T, typename Op>
        __global__ void
        unary_kernel(const T* input, T* output,
                     lighter::detail::OffsetCalculator<2> offset_calculator,
                     std::size_t numel, Op op)
        {
            std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
            std::size_t stride = blockDim.x * gridDim.x;

            for (; index < numel; index += stride)
            {
                // offsets = { result_offset, input_offset }
                const auto offsets = offset_calculator(index);
                output[offsets[0]] = op(input[offsets[1]]);
            }
        }

        template <typename T, typename Op>
        void launch_unary_kernel(
            const T* input, T* output,
            lighter::detail::OffsetCalculator<2> offset_calculator,
            std::size_t numel, Op op)
        {
            const auto block_count =
                get_block_count(numel, constants::operation_threads_per_block);
            unary_kernel<<<block_count,
                           constants::operation_threads_per_block>>>(
                input, output, offset_calculator, numel, op);
        }
    } // namespace detail

    template <typename T, typename Op>
    void
    unary_elementwise(const T* input, T* output,
                      lighter::detail::OffsetCalculator<2> offset_calculator,
                      std::size_t numel, Op op)
    {
        detail::launch_unary_kernel(input, output, offset_calculator, numel,
                                    op);
    }
} // namespace lighter::cuda
