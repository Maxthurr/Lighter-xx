/**
 * @file matmul.hpp
 * @brief CPU backend interface for matrix multiplication kernels.
 */

#pragma once

#include "backends/cpu/constants.hpp"

#include <algorithm>
#include <cstddef>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>

namespace lighter::cpu
{
    /**
     * @brief TBB-parallelized `i-k-j` 2-D matrix multiplication (fast when
     *        `rhs` fits in L3 cache).
     */
    template <typename T>
    void matmul_2d_ikj(const T* lhs, const T* rhs, T* output, std::size_t m,
                       std::size_t k, std::size_t n)
    {
        if (m == 0 || n == 0)
            return;
        if (k == 0)
        {
            std::fill_n(output, m * n, T{0});
            return;
        }

        const tbb::blocked_range<std::size_t> range(0, m);

        tbb::parallel_for(
            range, [&](const tbb::blocked_range<std::size_t>& rows) {
                for (std::size_t i = rows.begin(); i < rows.end(); ++i)
                {
                    for (std::size_t j = 0; j < n; ++j)
                        output[i * n + j] = T{0};

                    for (std::size_t k_idx = 0; k_idx < k; ++k_idx)
                    {
                        const T a = lhs[i * k + k_idx];
                        if (a == T{0})
                            continue;

                        for (std::size_t j = 0; j < n; ++j)
                            output[i * n + j] += a * rhs[k_idx * n + j];
                    }
                }
            });
    }

    /**
     * @brief TBB-parallelized cache-blocked 2-D matrix multiplication (fast
     *        when `rhs` exceeds L3 cache).
     */
    template <typename T>
    void matmul_2d_tiled(const T* lhs, const T* rhs, T* output, std::size_t m,
                         std::size_t k, std::size_t n)
    {
        if (m == 0 || n == 0)
            return;
        if (k == 0)
        {
            std::fill_n(output, m * n, T{0});
            return;
        }

        constexpr std::size_t block = constants::matmul_tile_size;
        const tbb::blocked_range<std::size_t> range(0, m, block);

        tbb::parallel_for(
            range, [&](const tbb::blocked_range<std::size_t>& rows) {
                const std::size_t i_begin = rows.begin();
                const std::size_t i_end = rows.end();

                for (std::size_t i = i_begin; i < i_end; ++i)
                    for (std::size_t j = 0; j < n; ++j)
                        output[i * n + j] = T{0};

                for (std::size_t i0 = i_begin; i0 < i_end; i0 += block)
                {
                    const std::size_t i_max = std::min(i0 + block, i_end);

                    for (std::size_t k0 = 0; k0 < k; k0 += block)
                    {
                        const std::size_t k_max = std::min(k0 + block, k);

                        for (std::size_t j0 = 0; j0 < n; j0 += block)
                        {
                            const std::size_t j_max = std::min(j0 + block, n);

                            for (std::size_t i = i0; i < i_max; i++)
                            {
                                for (std::size_t k_idx = k0; k_idx < k_max;
                                     ++k_idx)
                                {
                                    const T a = lhs[i * k + k_idx];
                                    for (std::size_t j = j0; j < j_max; ++j)
                                        output[i * n + j] +=
                                            a * rhs[k_idx * n + j];
                                }
                            }
                        }
                    }
                }
            });
    }

    /**
     * @brief Computes row-major contiguous 2-D matrix multiplication:
     *        `output = lhs @ rhs`.
     *
     * Dispatches to @ref matmul_2d_ikj when `rhs` fits within
     * `constants::matmul_tiled_rhs_threshold_bytes`, and to
     * @ref matmul_2d_tiled otherwise.
     *
     * \f[
     *   C_{i,j} = \sum_{p=0}^{K-1} A_{i,p}\, B_{p,j}
     * \f]
     *
     * @tparam T Scalar element type.
     * @param lhs Pointer to contiguous row-major matrix of shape `(m, k)`.
     * @param rhs Pointer to contiguous row-major matrix of shape `(k, n)`.
     * @param output Pointer to contiguous row-major matrix of shape `(m, n)`.
     *               The kernel overwrites every element (caller does not need
     *               to zero-initialize @p output).
     * @param m Number of rows in @p lhs and @p output.
     * @param k Shared inner dimension (columns of @p lhs, rows of @p rhs).
     * @param n Number of columns in @p rhs and @p output.
     */
    template <typename T>
    void matmul_2d(const T* lhs, const T* rhs, T* output, std::size_t m,
                   std::size_t k, std::size_t n)
    {
        if (m == 0 || n == 0)
            return;
        if (k == 0)
        {
            std::fill_n(output, m * n, T{0});
            return;
        }

        const std::size_t rhs_bytes = k * n * sizeof(T);
        if (rhs_bytes > constants::matmul_tiled_rhs_threshold_bytes)
            matmul_2d_tiled(lhs, rhs, output, m, k, n);
        else
            matmul_2d_ikj(lhs, rhs, output, m, k, n);
    }
} // namespace lighter::cpu
