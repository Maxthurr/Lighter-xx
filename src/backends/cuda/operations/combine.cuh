/**
 * @file combine.cuh
 * @brief CUDA kernels for copying input slices into a contiguous `cat` output.
 */

#pragma once

#include "backends/cuda/constants.cuh"
#include "backends/cuda/utils/device_utils.cuh"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <cuda_runtime.h>
#include <vector>

namespace lighter::cuda
{
    namespace detail
    {
        /**
         * @brief Grid-stride kernel copying a contiguous input slice into its
         *        offset inside `dst`.
         */
        template <typename T>
        __global__ void cat_copy_contiguous_kernel(const T* src, T* dst,
                                                   std::size_t total_count,
                                                   std::size_t src_row_elems,
                                                   std::size_t out_row_elems,
                                                   std::size_t dst_col_offset)
        {
            std::size_t idx =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t grid_stride =
                static_cast<std::size_t>(blockDim.x) * gridDim.x;

            for (; idx < total_count; idx += grid_stride)
            {
                const std::size_t o = idx / src_row_elems;
                const std::size_t rem = idx % src_row_elems;
                dst[o * out_row_elems + dst_col_offset + rem] = src[idx];
            }
        }

        /**
         * @brief Grid-stride kernel copying a non-contiguous input slice into
         *        `dst` using `OffsetCalculator<1>`.
         */
        template <typename T>
        __global__ void cat_copy_strided_kernel(
            const T* src, T* dst, lighter::detail::OffsetCalculator<1> calc,
            std::size_t total_count, std::size_t src_row_elems,
            std::size_t out_row_elems, std::size_t dst_col_offset)
        {
            std::size_t idx =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t grid_stride =
                static_cast<std::size_t>(blockDim.x) * gridDim.x;

            for (; idx < total_count; idx += grid_stride)
            {
                const std::size_t o = idx / src_row_elems;
                const std::size_t rem = idx % src_row_elems;
                dst[o * out_row_elems + dst_col_offset + rem] =
                    src[calc(idx)[0]];
            }
        }

        /**
         * @brief Launches a device-to-device copy (`cudaMemcpy` when
         *        `outer == 1`, or @ref cat_copy_contiguous_kernel otherwise).
         */
        template <typename T>
        void cat_copy_contiguous(const T* src, T* dst, std::size_t src_offset,
                                 std::size_t outer, std::size_t inner,
                                 std::size_t src_cat_size,
                                 std::size_t total_cat_size,
                                 std::size_t dim_offset)
        {
            const std::size_t src_row_elems = src_cat_size * inner;
            const std::size_t out_row_elems = total_cat_size * inner;
            const std::size_t dst_col_offset = dim_offset * inner;
            const std::size_t total_count = outer * src_row_elems;

            if (total_count == 0)
                return;

            if (outer == 1)
            {
                check_cuda_error(cudaMemcpy(dst + dst_col_offset,
                                            src + src_offset,
                                            total_count * sizeof(T),
                                            cudaMemcpyDeviceToDevice),
                                 "Failed to copy contiguous cat slice on CUDA");
                return;
            }

            constexpr unsigned int threads =
                constants::operation_threads_per_block;
            const auto blocks = static_cast<unsigned int>(
                get_block_count(total_count, threads));
            cat_copy_contiguous_kernel<<<blocks, threads>>>(
                src + src_offset, dst, total_count, src_row_elems,
                out_row_elems, dst_col_offset);
            check_cuda_error(cudaGetLastError(),
                             "Failed to launch cat_copy_contiguous_kernel");
        }

        /**
         * @brief Launches @ref cat_copy_strided_kernel for a non-contiguous
         *        input slice.
         */
        template <typename T>
        void cat_copy_strided(const T* src, T* dst,
                              const lighter::detail::OffsetCalculator<1>& calc,
                              std::size_t total_count, std::size_t inner,
                              std::size_t src_cat_size,
                              std::size_t total_cat_size,
                              std::size_t dim_offset)
        {
            if (total_count == 0)
                return;

            const std::size_t src_row_elems = src_cat_size * inner;
            const std::size_t out_row_elems = total_cat_size * inner;
            const std::size_t dst_col_offset = dim_offset * inner;

            constexpr unsigned int threads =
                constants::operation_threads_per_block;
            const auto blocks = static_cast<unsigned int>(
                get_block_count(total_count, threads));
            cat_copy_strided_kernel<<<blocks, threads>>>(
                src, dst, calc, total_count, src_row_elems, out_row_elems,
                dst_col_offset);
            check_cuda_error(cudaGetLastError(),
                             "Failed to launch cat_copy_strided_kernel");
        }
    } // namespace detail

    /**
     * @brief Copies one input tensor into its slice of a contiguous `cat`
     *        output buffer on CUDA.
     *
     * Selects the contiguous path (`cudaMemcpyDeviceToDevice` when
     * `outer == 1`, or @ref detail::cat_copy_contiguous_kernel otherwise) when
     * @p is_contiguous is `true`; otherwise launches
     * @ref detail::cat_copy_strided_kernel directly into @p dst.
     *
     * @tparam T Element scalar type.
     * @param src Device pointer to the input tensor's storage base.
     * @param dst Device pointer to the contiguous output tensor's storage base.
     * @param shape Input tensor shape.
     * @param strides Input tensor strides (in elements).
     * @param src_offset Input tensor storage offset (in elements).
     * @param outer Product of dimensions before `cat_dim`.
     * @param inner Product of dimensions after `cat_dim`.
     * @param src_cat_size Input tensor size along `cat_dim`.
     * @param total_cat_size Output tensor size along `cat_dim`.
     * @param dim_offset Starting index of this input slice along `cat_dim`.
     * @param is_contiguous Whether the input tensor is contiguous in memory.
     */
    template <typename T>
    void cat_copy_input(const T* src, T* dst,
                        const std::vector<std::size_t>& shape,
                        const std::vector<std::ptrdiff_t>& strides,
                        std::ptrdiff_t src_offset, std::size_t outer,
                        std::size_t inner, std::size_t src_cat_size,
                        std::size_t total_cat_size, std::size_t dim_offset,
                        bool is_contiguous)
    {
        if (is_contiguous)
        {
            detail::cat_copy_contiguous(
                src, dst, static_cast<std::size_t>(src_offset), outer, inner,
                src_cat_size, total_cat_size, dim_offset);
        }
        else
        {
            const std::size_t total_count = outer * src_cat_size * inner;
            const lighter::detail::OffsetCalculator<1> calc(shape, {strides},
                                                            {src_offset});
            detail::cat_copy_strided(src, dst, calc, total_count, inner,
                                     src_cat_size, total_cat_size, dim_offset);
        }
    }
} // namespace lighter::cuda
