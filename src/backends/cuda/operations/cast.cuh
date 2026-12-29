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
        template <typename SrcT, typename DstT>
        __global__ void cast_contiguous_kernel(const SrcT* src, DstT* dst,
                                               std::size_t numel)
        {
            std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            for (; index < numel; index += stride)
                dst[index] = static_cast<DstT>(src[index]);
        }

        template <typename SrcT, typename DstT>
        __global__ void
        cast_kernel(const SrcT* src, DstT* dst,
                    lighter::detail::OffsetCalculator<2> offset_calculator,
                    std::size_t numel)
        {
            std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            for (; index < numel; index += stride)
            {
                const auto offsets = offset_calculator(index);
                dst[offsets[0]] = static_cast<DstT>(src[offsets[1]]);
            }
        }
    } // namespace detail

    template <typename SrcT, typename DstT>
    void cast_copy(const SrcT* src, DstT* dst,
                   lighter::detail::OffsetCalculator<2> offset_calculator,
                   std::size_t numel, std::ptrdiff_t src_offset,
                   bool is_contiguous)
    {
        const auto block_count =
            get_block_count(numel, constants::operation_threads_per_block);

        if (is_contiguous)
        {
            detail::cast_contiguous_kernel<SrcT, DstT>
                <<<block_count, constants::operation_threads_per_block>>>(
                    src + src_offset, dst, numel);
        }
        else
        {
            detail::cast_kernel<SrcT, DstT>
                <<<block_count, constants::operation_threads_per_block>>>(
                    src, dst, offset_calculator, numel);
        }
    }
} // namespace lighter::cuda
