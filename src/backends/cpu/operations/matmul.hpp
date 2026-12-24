/**
 * @file matmul.hpp
 * @brief CPU backend interface for matrix multiplication kernels.
 *
 * @note Some kernels in this file are not used in production dispatch and are
 *       retained solely for benchmarking and reference.
 */

#pragma once

#include "backends/cpu/constants.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <algorithm>
#include <cstddef>
#include <lighter/macros.hpp>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <type_traits>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace lighter::cpu
{
    namespace detail
    {
        /**
         * @brief `mr x nr` register-blocked micro-kernel keeping `output`
         *        accumulators in SIMD registers across `[k0, k_max)`.
         * @tparam T Scalar element type.
         * @param lhs Contiguous `(m, k)` left operand.
         * @param rhs Contiguous `(k, n)` right operand.
         * @param output Contiguous `(m, n)` output buffer (accumulated into).
         * @param k Shared inner dimension.
         * @param n Number of columns in @p rhs and @p output.
         * @param i Starting row index in @p lhs and @p output.
         * @param j Starting column index in @p rhs and @p output.
         * @param k0 Inclusive start of the `k` block.
         * @param k_max Exclusive end of the `k` block.
         */
        template <typename T>
        inline void matmul_microkernel_4x16(const T* LIGHTER_RESTRICT lhs,
                                            const T* LIGHTER_RESTRICT rhs,
                                            T* LIGHTER_RESTRICT output,
                                            std::size_t k, std::size_t n,
                                            std::size_t i, std::size_t j,
                                            std::size_t k0, std::size_t k_max)
        {
            constexpr std::size_t mr = constants::matmul_mr;
            constexpr std::size_t nr = constants::matmul_nr;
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

        /**
         * @brief Scalar/auto-vectorized `i-k-j` helper used for remainder rows
         *        and columns that do not fill a micro-tile (and the small
         *        single-threaded fast path).
         * @tparam T Scalar element type.
         * @param lhs Contiguous `(m, k)` left operand.
         * @param rhs Contiguous `(k, n)` right operand.
         * @param output Contiguous `(m, n)` output buffer (accumulated into).
         * @param k Shared inner dimension.
         * @param n Number of columns in @p rhs and @p output.
         * @param i_begin Inclusive start row.
         * @param i_end Exclusive end row.
         * @param k0 Inclusive start of the `k` block.
         * @param k_max Exclusive end of the `k` block.
         * @param j_begin Inclusive start column.
         * @param j_end Exclusive end column.
         */
        template <typename T>
        inline void matmul_tile_ikj(const T* LIGHTER_RESTRICT lhs,
                                    const T* LIGHTER_RESTRICT rhs,
                                    T* LIGHTER_RESTRICT output, std::size_t k,
                                    std::size_t n, std::size_t i_begin,
                                    std::size_t i_end, std::size_t k0,
                                    std::size_t k_max, std::size_t j_begin,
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

        /**
         * @brief Packs a `k_len x 16` strip of `rhs` into contiguous row-major
         *        layout.
         * @param rhs Source `(k, n)` right operand.
         * @param dst Destination contiguous buffer of size `k_len * 16`.
         * @param n Row stride (columns) of @p rhs.
         * @param k0 Starting row index in @p rhs.
         * @param k_len Number of rows to pack.
         * @param j Starting column index in @p rhs.
         */
        inline void pack_rhs_16cols(const float* LIGHTER_RESTRICT rhs,
                                    float* LIGHTER_RESTRICT dst, std::size_t n,
                                    std::size_t k0, std::size_t k_len,
                                    std::size_t j)
        {
            constexpr std::size_t nr = constants::matmul_nr;
            for (std::size_t p = 0; p < k_len; ++p)
            {
                const float* src_row = rhs + (k0 + p) * n + j;
                float* dst_row = dst + p * nr;
                for (std::size_t c = 0; c < nr; ++c)
                    dst_row[c] = src_row[c];
            }
        }

        /**
         * @brief Packs a `6 x k_len` strip of `lhs` into transposed
         *        `[k_len][6]` layout so `a0..a5` are contiguous per `p`.
         * @param lhs Source `(m, k)` left operand.
         * @param dst Destination contiguous buffer of size `k_len * 6`.
         * @param k Row stride (columns) of @p lhs.
         * @param i Starting row index in @p lhs.
         * @param k0 Starting column index in @p lhs.
         * @param k_len Number of columns to pack.
         */
        inline void pack_lhs_6rows_transposed(const float* LIGHTER_RESTRICT lhs,
                                              float* LIGHTER_RESTRICT dst,
                                              std::size_t k, std::size_t i,
                                              std::size_t k0, std::size_t k_len)
        {
            for (std::size_t p = 0; p < k_len; ++p)
            {
                const std::size_t col = k0 + p;
                float* dst_row = dst + p * 6;
                dst_row[0] = lhs[(i + 0) * k + col];
                dst_row[1] = lhs[(i + 1) * k + col];
                dst_row[2] = lhs[(i + 2) * k + col];
                dst_row[3] = lhs[(i + 3) * k + col];
                dst_row[4] = lhs[(i + 4) * k + col];
                dst_row[5] = lhs[(i + 5) * k + col];
            }
        }

        /**
         * @brief Explicit AVX2+FMA `6x16` micro-kernel on packed
         *        `pack_a[k_len][6]` and `pack_b[k_len][16]` buffers.
         * @param pack_a Packed transposed `lhs` strip (`k_len * 6`).
         * @param pack_b Packed contiguous `rhs` strip (`k_len * 16`, 64-byte
         *               aligned).
         * @param output Contiguous `(m, n)` output buffer (accumulated into).
         * @param n Number of columns in @p output.
         * @param i Starting row index in @p output.
         * @param j Starting column index in @p output.
         * @param k_len Number of `k` steps to accumulate.
         */
        inline void matmul_microkernel_6x16_avx2_packed(
            const float* LIGHTER_RESTRICT pack_a,
            const float* LIGHTER_RESTRICT pack_b,
            float* LIGHTER_RESTRICT output, std::size_t n, std::size_t i,
            std::size_t j, std::size_t k_len)
        {
#if defined(__AVX2__) && defined(__FMA__)
            // Register accumulators
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
            __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

            for (std::size_t p = 0; p < k_len; ++p)
            {
                const float* a_vec = pack_a + p * 6;
                const float* b_row = pack_b + p * 16;

                // Load 16 contiguous floats from pack_b into 2 YMM registers
                const __m256 b0 = _mm256_load_ps(b_row);
                const __m256 b1 = _mm256_load_ps(b_row + 8);

                // Accumulate the scalars into each row
                __m256 a = _mm256_broadcast_ss(a_vec + 0);
                c00 = _mm256_fmadd_ps(a, b0, c00);
                c01 = _mm256_fmadd_ps(a, b1, c01);

                a = _mm256_broadcast_ss(a_vec + 1);
                c10 = _mm256_fmadd_ps(a, b0, c10);
                c11 = _mm256_fmadd_ps(a, b1, c11);

                a = _mm256_broadcast_ss(a_vec + 2);
                c20 = _mm256_fmadd_ps(a, b0, c20);
                c21 = _mm256_fmadd_ps(a, b1, c21);

                a = _mm256_broadcast_ss(a_vec + 3);
                c30 = _mm256_fmadd_ps(a, b0, c30);
                c31 = _mm256_fmadd_ps(a, b1, c31);

                a = _mm256_broadcast_ss(a_vec + 4);
                c40 = _mm256_fmadd_ps(a, b0, c40);
                c41 = _mm256_fmadd_ps(a, b1, c41);

                a = _mm256_broadcast_ss(a_vec + 5);
                c50 = _mm256_fmadd_ps(a, b0, c50);
                c51 = _mm256_fmadd_ps(a, b1, c51);
            }

            // Accumulate into the output
            const auto add_store = [&](std::size_t r, __m256 v0, __m256 v1) {
                float* c_row = output + (i + r) * n + j;
                _mm256_storeu_ps(c_row,
                                 _mm256_add_ps(_mm256_loadu_ps(c_row), v0));
                _mm256_storeu_ps(c_row + 8,
                                 _mm256_add_ps(_mm256_loadu_ps(c_row + 8), v1));
            };
            add_store(0, c00, c01);
            add_store(1, c10, c11);
            add_store(2, c20, c21);
            add_store(3, c30, c31);
            add_store(4, c40, c41);
            add_store(5, c50, c51);
#else
            (void)pack_a;
            (void)pack_b;
            (void)output;
            (void)n;
            (void)i;
            (void)j;
            (void)k_len;
#endif
        }
    } // namespace detail

    /**
     * @brief TBB-parallelized `i-k-j` 2-D matrix multiplication (fast when
     *        `rhs` fits in L3 cache).
     * @tparam T Scalar element type.
     * @param lhs Contiguous `(m, k)` left operand.
     * @param rhs Contiguous `(k, n)` right operand.
     * @param output Contiguous `(m, n)` output buffer (overwritten).
     * @param m Number of rows in @p lhs and @p output.
     * @param k Shared inner dimension.
     * @param n Number of columns in @p rhs and @p output.
     */
    template <typename T>
    void matmul_2d_ikj(const T* LIGHTER_RESTRICT lhs,
                       const T* LIGHTER_RESTRICT rhs,
                       T* LIGHTER_RESTRICT output, std::size_t m, std::size_t k,
                       std::size_t n)
    {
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
     * @brief TBB-parallelized cache-blocked 2-D matrix multiplication (kept for
     *        benchmarking against register-blocked kernels).
     * @note Unused in the project (not called by `matmul_2d` or
     *       `matmul_batched`).
     * @tparam T Scalar element type.
     * @param lhs Contiguous `(m, k)` left operand.
     * @param rhs Contiguous `(k, n)` right operand.
     * @param output Contiguous `(m, n)` output buffer (overwritten).
     * @param m Number of rows in @p lhs and @p output.
     * @param k Shared inner dimension.
     * @param n Number of columns in @p rhs and @p output.
     */
    template <typename T>
    void matmul_2d_tiled(const T* LIGHTER_RESTRICT lhs,
                         const T* LIGHTER_RESTRICT rhs,
                         T* LIGHTER_RESTRICT output, std::size_t m,
                         std::size_t k, std::size_t n)
    {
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

    /**
     * @brief TBB-parallelized register-blocked (`4x16`) + cache-blocked 2-D
     *        matrix multiplication (generic fallback for non-`float` types and
     *        CPUs without AVX2+FMA).
     * @tparam T Scalar element type.
     * @param lhs Contiguous `(m, k)` left operand.
     * @param rhs Contiguous `(k, n)` right operand.
     * @param output Contiguous `(m, n)` output buffer (overwritten).
     * @param m Number of rows in @p lhs and @p output.
     * @param k Shared inner dimension.
     * @param n Number of columns in @p rhs and @p output.
     */
    template <typename T>
    void matmul_2d_regblocked(const T* LIGHTER_RESTRICT lhs,
                              const T* LIGHTER_RESTRICT rhs,
                              T* LIGHTER_RESTRICT output, std::size_t m,
                              std::size_t k, std::size_t n)
    {
        constexpr std::size_t mr = constants::matmul_mr;
        constexpr std::size_t nr = constants::matmul_nr;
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
     * @brief TBB-parallelized packed AVX2+FMA `6x16` matrix multiplication
     *        using a single shared `pack_b` buffer (`KC = 64`, `NC = 256`)
     *        packed once per `(k0, j0)` tile and read by all TBB workers.
     * @param lhs Contiguous `(m, k)` left operand.
     * @param rhs Contiguous `(k, n)` right operand.
     * @param output Contiguous `(m, n)` output buffer (overwritten).
     * @param m Number of rows in @p lhs and @p output.
     * @param k Shared inner dimension.
     * @param n Number of columns in @p rhs and @p output.
     */
    inline void matmul_2d_packed_6x16_avx2(const float* LIGHTER_RESTRICT lhs,
                                           const float* LIGHTER_RESTRICT rhs,
                                           float* LIGHTER_RESTRICT output,
                                           std::size_t m, std::size_t k,
                                           std::size_t n)
    {
        constexpr std::size_t mr = 6;
        constexpr std::size_t nr = constants::matmul_nr; // 16
        constexpr std::size_t kc = 64;
        constexpr std::size_t nc = 256;

        std::fill_n(output, m * n, 0.0f);
        alignas(64) float pack_b[kc * nc];

        for (std::size_t k0 = 0; k0 < k; k0 += kc)
        {
            const std::size_t k_max = std::min(k0 + kc, k);
            const std::size_t k_len = k_max - k0;
            for (std::size_t j0 = 0; j0 < n; j0 += nc)
            {
                const std::size_t j_max = std::min(j0 + nc, n);

                // Pack each nr-wide strip of rhs ONCE, shared by all threads
                std::size_t jp = j0;
                std::size_t num_panels = 0;
                for (; jp + nr <= j_max; jp += nr, ++num_panels)
                    detail::pack_rhs_16cols(rhs,
                                            pack_b + num_panels * k_len * nr, n,
                                            k0, k_len, jp);
                const std::size_t j_tail = jp;

                tbb::parallel_for(
                    tbb::blocked_range<std::size_t>(0, m),
                    [&](const tbb::blocked_range<std::size_t>& rows) {
                        const std::size_t i_begin = rows.begin();
                        const std::size_t i_end = rows.end();
                        alignas(64) float pack_a[kc * mr]; // 1.5 KB, fits in L1

                        std::size_t i = i_begin;
                        for (; i + mr <= i_end; i += mr)
                        {
                            detail::pack_lhs_6rows_transposed(lhs, pack_a, k, i,
                                                              k0, k_len);

                            for (std::size_t p_idx = 0; p_idx < num_panels;
                                 ++p_idx)
                                detail::matmul_microkernel_6x16_avx2_packed(
                                    pack_a, pack_b + p_idx * k_len * nr, output,
                                    n, i, j0 + p_idx * nr, k_len);

                            if (j_tail < j_max)
                                detail::matmul_tile_ikj(lhs, rhs, output, k, n,
                                                        i, i + mr, k0, k_max,
                                                        j_tail, j_max);
                        }

                        detail::matmul_tile_ikj(lhs, rhs, output, k, n, i,
                                                i_end, k0, k_max, j0, j_max);
                    });
            }
        }
    }

    /**
     * @brief Computes row-major contiguous 2-D matrix multiplication:
     *        `output = lhs @ rhs`.
     *
     * Dispatches `float` matrices on AVX2+FMA CPUs to
     * `matmul_2d_packed_6x16_avx2`; otherwise dispatches to
     * `matmul_2d_regblocked` when `rhs` exceeds
     * `constants::matmul_tiled_rhs_threshold_bytes`, and to `matmul_2d_ikj`
     * for smaller matrices.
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
    void matmul_2d(const T* LIGHTER_RESTRICT lhs, const T* LIGHTER_RESTRICT rhs,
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

        // Avoid TBB overhead if matrix is small enough
        constexpr std::size_t threshold =
            constants::matmul_parallel_threshold_ops;
        if (m <= threshold / k && (m * k) <= threshold / n)
        {
            std::fill_n(output, m * n, T{0});
            detail::matmul_tile_ikj(lhs, rhs, output, k, n, 0, m, 0, k, 0, n);
            return;
        }

#if defined(__AVX2__) && defined(__FMA__)
        if constexpr (std::is_same_v<T, float>)
        {
            matmul_2d_packed_6x16_avx2(lhs, rhs, output, m, k, n);
            return;
        }
#endif

        const std::size_t rhs_bytes = k * n * sizeof(T);
        if (rhs_bytes > constants::matmul_tiled_rhs_threshold_bytes)
            matmul_2d_regblocked(lhs, rhs, output, m, k, n);
        else
            matmul_2d_ikj(lhs, rhs, output, m, k, n);
    }

    /**
     * @brief Computes batched row-major contiguous matrix multiplication on
     *        CPU. Parallelizes across batch slices when each matrix is small,
     *        and delegates large slices directly to `matmul_2d`.
     * @tparam T Scalar element type.
     * @param lhs Base pointer to contiguous `lhs` storage.
     * @param rhs Base pointer to contiguous `rhs` storage.
     * @param output Base pointer to contiguous `(batch_count, m, n)` output.
     * @param m Number of rows per matrix slice in @p lhs and @p output.
     * @param k Shared inner dimension per slice.
     * @param n Number of columns per matrix slice in @p rhs and @p output.
     * @param batch_offset_calc Offset calculator mapping batch index to
     *                          `{lhs_off, rhs_off}` element offsets.
     * @param batch_count Number of matrices in the batch.
     */
    template <typename T>
    void matmul_batched(const T* LIGHTER_RESTRICT lhs,
                        const T* LIGHTER_RESTRICT rhs,
                        T* LIGHTER_RESTRICT output, std::size_t m,
                        std::size_t k, std::size_t n,
                        lighter::detail::OffsetCalculator<2> batch_offset_calc,
                        std::size_t batch_count)
    {
        if (batch_count == 0 || m == 0 || n == 0)
            return;
        if (k == 0)
        {
            std::fill_n(output, batch_count * m * n, T{0});
            return;
        }
        if (batch_count == 1)
        {
            const auto [lhs_off, rhs_off] = batch_offset_calc(0);
            matmul_2d<T>(lhs + lhs_off, rhs + rhs_off, output, m, k, n);
            return;
        }

        constexpr std::size_t threshold =
            constants::matmul_parallel_threshold_ops;
        const bool small_matrices =
            m <= threshold / k && (m * k) <= threshold / n;
        const std::size_t out_mat_size = m * n;

        if (small_matrices)
        {
            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(0, batch_count),
                [&](const tbb::blocked_range<std::size_t>& batches) {
                    for (std::size_t b = batches.begin(); b < batches.end();
                         ++b)
                    {
                        const auto [lhs_off, rhs_off] = batch_offset_calc(b);
                        T* out_slice = output + b * out_mat_size;
                        std::fill_n(out_slice, out_mat_size, T{0});
                        detail::matmul_tile_ikj(lhs + lhs_off, rhs + rhs_off,
                                                out_slice, k, n, 0, m, 0, k, 0,
                                                n);
                    }
                });
            return;
        }

        for (std::size_t b = 0; b < batch_count; ++b)
        {
            const auto [lhs_off, rhs_off] = batch_offset_calc(b);
            matmul_2d<T>(lhs + lhs_off, rhs + rhs_off,
                         output + b * out_mat_size, m, k, n);
        }
    }
} // namespace lighter::cpu
