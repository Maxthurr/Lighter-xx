/**
 * @file combine.hpp
 * @brief CPU kernels for copying input slices into a contiguous `cat` output.
 */

#pragma once

#include "backends/cpu/constants.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <cstring>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <vector>

namespace lighter::cpu
{
    namespace detail
    {
        /**
         * @brief Copies a contiguous input slice using `std::memcpy` per outer
         *        row (parallelized with TBB when `outer > 1`).
         */
        template <typename T>
        void cat_copy_contiguous(const T* src, T* dst, std::size_t src_offset,
                                 std::size_t outer, std::size_t inner,
                                 std::size_t src_cat_size,
                                 std::size_t total_cat_size,
                                 std::size_t dim_offset)
        {
            const std::size_t inner_bytes = inner * sizeof(T);
            const std::size_t chunk_bytes = src_cat_size * inner_bytes;
            const std::size_t out_row_bytes = total_cat_size * inner_bytes;
            const std::size_t dst_col_bytes = dim_offset * inner_bytes;

            const T* src_base = src + src_offset;
            auto* dst_base = reinterpret_cast<std::byte*>(dst);

            if (outer == 1)
                std::memcpy(dst_base + dst_col_bytes, src_base, chunk_bytes);
            else
            {
                tbb::parallel_for(
                    tbb::blocked_range<std::size_t>(0, outer),
                    [=](const tbb::blocked_range<std::size_t>& range) {
                        for (std::size_t o = range.begin(); o < range.end();
                             ++o)
                        {
                            std::memcpy(
                                dst_base + o * out_row_bytes + dst_col_bytes,
                                reinterpret_cast<const std::byte*>(src_base) +
                                    o * chunk_bytes,
                                chunk_bytes);
                        }
                    });
            }
        }

        /**
         * @brief Copies a non-contiguous input slice directly into `dst` using
         *        `OffsetCalculator<1>` (parallelized with TBB).
         */
        template <typename T>
        void cat_copy_strided(const T* src, T* dst,
                              const lighter::detail::OffsetCalculator<1>& calc,
                              std::size_t total_count, std::size_t inner,
                              std::size_t src_cat_size,
                              std::size_t total_cat_size,
                              std::size_t dim_offset)
        {
            const std::size_t src_row_elems = src_cat_size * inner;
            const std::size_t out_row_elems = total_cat_size * inner;
            const std::size_t dst_col_offset = dim_offset * inner;

            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(
                    0, total_count, constants::strided_copy_grain_size),
                [&](const tbb::blocked_range<std::size_t>& range) {
                    for (std::size_t idx = range.begin(); idx < range.end();
                         ++idx)
                    {
                        const std::size_t o = idx / src_row_elems;
                        const std::size_t rem = idx % src_row_elems;
                        const std::size_t dst_idx =
                            o * out_row_elems + dst_col_offset + rem;
                        dst[dst_idx] = src[calc(idx)[0]];
                    }
                });
        }
    } // namespace detail

    /**
     * @brief Copies one input tensor into its slice of a contiguous `cat`
     *        output buffer on CPU.
     *
     * Selects the `std::memcpy` fast path when @p is_contiguous is `true` and
     * skips constructing an `OffsetCalculator<1>`; otherwise performs a
     * single-pass strided copy directly into @p dst.
     *
     * @tparam T Element scalar type.
     * @param src Pointer to the input tensor's storage base.
     * @param dst Pointer to the contiguous output tensor's storage base.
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
} // namespace lighter::cpu
