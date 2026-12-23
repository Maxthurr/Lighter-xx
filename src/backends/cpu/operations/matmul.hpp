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

#if defined(__GNUC__) || defined(__clang__)
#define LIGHTER_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define LIGHTER_RESTRICT __restrict
#else
#define LIGHTER_RESTRICT
#endif

namespace lighter::cpu
{
    /**
     * @brief TBB-parallelized `i-k-j` 2-D matrix multiplication (fast when
     *        `rhs` fits in L3 cache).
     */
    template <typename T>
    void matmul_2d_ikj(const T* LIGHTER_RESTRICT lhs,
                       const T* LIGHTER_RESTRICT rhs,
                       T* LIGHTER_RESTRICT output, std::size_t m, std::size_t k,
                       std::size_t n)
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
    void matmul_2d_tiled(const T* LIGHTER_RESTRICT lhs,
                         const T* LIGHTER_RESTRICT rhs,
                         T* LIGHTER_RESTRICT output, std::size_t m,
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

                            for (std::size_t i = i0; i < i_max; ++i)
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

    namespace detail
    {
        template <typename T>
        inline void matmul_microkernel_4x16(const T* LIGHTER_RESTRICT lhs,
                                            const T* LIGHTER_RESTRICT rhs,
                                            T* LIGHTER_RESTRICT output,
                                            std::size_t k, std::size_t n,
                                            std::size_t i, std::size_t j,
                                            std::size_t k0, std::size_t k_max)
        {
            constexpr std::size_t mr = 4;
            constexpr std::size_t nr = 16;
            T acc[mr][nr]{};

            for (std::size_t p = k0; p < k_max; ++p)
            {
                const T* b_row = rhs + p * n + j;
                const T a0 = lhs[(i + 0) * k + p];
                const T a1 = lhs[(i + 1) * k + p];
                const T a2 = lhs[(i + 2) * k + p];
                const T a3 = lhs[(i + 3) * k + p];
                for (std::size_t c = 0; c < nr; ++c)
                {
                    const T b = b_row[c];
                    acc[0][c] += a0 * b;
                    acc[1][c] += a1 * b;
                    acc[2][c] += a2 * b;
                    acc[3][c] += a3 * b;
                }
            }

            for (std::size_t r = 0; r < mr; ++r)
            {
                T* c_row = output + (i + r) * n + j;
                for (std::size_t c = 0; c < nr; ++c)
                    c_row[c] += acc[r][c];
            }
        }

        template <typename T>
        inline void
        matmul_tile_ikj(const T* LIGHTER_RESTRICT lhs,
                        const T* LIGHTER_RESTRICT rhs,
                        T* LIGHTER_RESTRICT output, std::size_t k,
                        std::size_t n, std::size_t i_begin, std::size_t i_end,
                        std::size_t k0, std::size_t k_max, std::size_t j_begin,
                        std::size_t j_end)
        {
            for (std::size_t i = i_begin; i < i_end; ++i)
            {
                T* c_row = output + i * n;
                for (std::size_t p = k0; p < k_max; ++p)
                {
                    const T a = lhs[i * k + p];
                    const T* b_row = rhs + p * n;
                    for (std::size_t j = j_begin; j < j_end; ++j)
                        c_row[j] += a * b_row[j];
                }
            }
        }
    } // namespace detail

    /**
     * @brief TBB-parallelized register-blocked (`4x16`) + cache-blocked 2-D
     *        matrix multiplication.
     *
     * Keeps a `4x16` patch of `output` in SIMD registers across each `k` block
     * instead of loading and storing `output` on every `k_idx` iteration.
     */
    template <typename T>
    void matmul_2d_regblocked(const T* LIGHTER_RESTRICT lhs,
                              const T* LIGHTER_RESTRICT rhs,
                              T* LIGHTER_RESTRICT output, std::size_t m,
                              std::size_t k, std::size_t n)
    {
        if (m == 0 || n == 0)
            return;
        if (k == 0)
        {
            std::fill_n(output, m * n, T{0});
            return;
        }

        constexpr std::size_t mr = 4;
        constexpr std::size_t nr = 16;
        constexpr std::size_t block = constants::matmul_tile_size;

        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0, m),
            [&](const tbb::blocked_range<std::size_t>& rows) {
                const std::size_t i_begin = rows.begin();
                const std::size_t i_end = rows.end();

                for (std::size_t i = i_begin; i < i_end; ++i)
                    std::fill_n(output + i * n, n, T{0});

                for (std::size_t k0 = 0; k0 < k; k0 += block)
                {
                    const std::size_t k_max = std::min(k0 + block, k);

                    for (std::size_t j0 = 0; j0 < n; j0 += block)
                    {
                        const std::size_t j_max = std::min(j0 + block, n);

                        std::size_t i = i_begin;
                        for (; i + mr <= i_end; i += mr)
                        {
                            std::size_t j = j0;
                            for (; j + nr <= j_max; j += nr)
                                detail::matmul_microkernel_4x16(
                                    lhs, rhs, output, k, n, i, j, k0, k_max);

                            // Remaining columns (< nr)
                            detail::matmul_tile_ikj(lhs, rhs, output, k, n, i,
                                                    i + mr, k0, k_max, j,
                                                    j_max);
                        }

                        // Remaining rows (< mr)
                        detail::matmul_tile_ikj(lhs, rhs, output, k, n, i,
                                                i_end, k0, k_max, j0, j_max);
                    }
                }
            });
    }

    /**
     * @brief Computes row-major contiguous 2-D matrix multiplication:
     *        `output = lhs @ rhs`.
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
            matmul_2d_regblocked(lhs, rhs, output, m, k, n);
        else
            matmul_2d_ikj(lhs, rhs, output, m, k, n);
    }
} // namespace lighter::cpu

#undef LIGHTER_RESTRICT
