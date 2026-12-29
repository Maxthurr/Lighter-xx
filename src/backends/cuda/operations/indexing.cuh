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
        __device__ inline void scatter_add(T* address, T value)
        {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
                atomicAdd(address, value);
        }

        template <typename T>
        __global__ void gather_forward_kernel(
            const T* input, const std::int64_t* index, T* output,
            lighter::detail::OffsetCalculator<3> offset_calc,
            std::ptrdiff_t dim_stride, std::size_t dim_size, std::size_t numel)
        {
            std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            for (; i < numel; i += stride)
            {
                const auto offsets = offset_calc(i);
                const std::int64_t idx = index[offsets[1]];
                if (idx >= 0 && static_cast<std::size_t>(idx) < dim_size)
                    output[offsets[0]] =
                        input[offsets[2] +
                              static_cast<std::ptrdiff_t>(idx) * dim_stride];
            }
        }

        template <typename T, bool UniqueIndices>
        __global__ void gather_backward_kernel(
            const T* grad, const std::int64_t* index, T* grad_input,
            lighter::detail::OffsetCalculator<3> offset_calc,
            std::ptrdiff_t dim_stride, std::size_t dim_size, std::size_t numel)
        {
            std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            for (; i < numel; i += stride)
            {
                const auto offsets = offset_calc(i);
                const std::int64_t idx = index[offsets[1]];
                if (idx >= 0 && static_cast<std::size_t>(idx) < dim_size)
                {
                    T* dst = &grad_input[offsets[2] +
                                         static_cast<std::ptrdiff_t>(idx) *
                                             dim_stride];
                    if constexpr (UniqueIndices)
                        *dst = grad[offsets[0]];
                    else
                        scatter_add(dst, grad[offsets[0]]);
                }
            }
        }

        template <typename T>
        __global__ void
        one_hot_forward_kernel(const std::int64_t* indices, T* output,
                               lighter::detail::OffsetCalculator<1> in_calc,
                               std::size_t num_classes, std::size_t numel)
        {
            std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t stride = blockDim.x * gridDim.x;

            for (; i < numel; i += stride)
            {
                const auto offsets = in_calc(i);
                const std::int64_t cls = indices[offsets[0]];
                if (cls >= 0 && static_cast<std::size_t>(cls) < num_classes)
                    output[i * num_classes + static_cast<std::size_t>(cls)] =
                        static_cast<T>(1);
            }
        }
    } // namespace detail

    template <typename T>
    void gather_forward(const T* input, const std::int64_t* index, T* output,
                        lighter::detail::OffsetCalculator<3> offset_calc,
                        std::ptrdiff_t dim_stride, std::size_t dim_size,
                        std::size_t numel)
    {
        const auto block_count =
            get_block_count(numel, constants::operation_threads_per_block);
        detail::gather_forward_kernel<T>
            <<<block_count, constants::operation_threads_per_block>>>(
                input, index, output, offset_calc, dim_stride, dim_size, numel);
    }

    template <typename T>
    void gather_backward(const T* grad, const std::int64_t* index,
                         T* grad_input,
                         lighter::detail::OffsetCalculator<3> offset_calc,
                         std::ptrdiff_t dim_stride, std::size_t dim_size,
                         std::size_t numel, bool unique_indices)
    {
        const auto block_count =
            get_block_count(numel, constants::operation_threads_per_block);
        if (unique_indices)
            detail::gather_backward_kernel<T, true>
                <<<block_count, constants::operation_threads_per_block>>>(
                    grad, index, grad_input, offset_calc, dim_stride, dim_size,
                    numel);
        else
            detail::gather_backward_kernel<T, false>
                <<<block_count, constants::operation_threads_per_block>>>(
                    grad, index, grad_input, offset_calc, dim_stride, dim_size,
                    numel);
    }

    template <typename T>
    void one_hot_forward(const std::int64_t* indices, T* output,
                         lighter::detail::OffsetCalculator<1> in_calc,
                         std::size_t num_classes, std::size_t numel)
    {
        const auto block_count =
            get_block_count(numel, constants::operation_threads_per_block);
        detail::one_hot_forward_kernel<T>
            <<<block_count, constants::operation_threads_per_block>>>(
                indices, output, in_calc, num_classes, numel);
    }
} // namespace lighter::cuda
