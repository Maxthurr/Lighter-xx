/**
 * @file matmul.cuh
 * @brief CUDA backend interface for matrix multiplication kernels.
 *
 * @note Some kernels in this file are not used in production dispatch and are
 *       retained solely for benchmarking and reference.
 */

#pragma once

#include "backends/cuda/constants.cuh"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <lighter/macros.hpp>
#include <type_traits>

namespace lighter::cuda
{
    namespace detail
    {
        /**
         * @brief Baseline one-thread-per-output kernel kept as a correctness
         *        reference and benchmark baseline.
         * @note Unused in the project (not called by `matmul_2d` or
         *       `matmul_batched`).
         * @tparam T Scalar element type.
         * @param lhs Device pointer to contiguous `(m, k)` left operand.
         * @param rhs Device pointer to contiguous `(k, n)` right operand.
         * @param output Device pointer to contiguous `(m, n)` output.
         * @param m Number of rows in @p lhs and @p output.
         * @param k Shared inner dimension.
         * @param n Number of columns in @p rhs and @p output.
         */
        template <typename T>
        __global__ void matmul_ikj(const T* LIGHTER_RESTRICT lhs,
                                   const T* LIGHTER_RESTRICT rhs,
                                   T* LIGHTER_RESTRICT output, std::size_t m,
                                   std::size_t k, std::size_t n)
        {
            const std::size_t col = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t row = blockIdx.y * blockDim.y + threadIdx.y;

            if (row >= m || col >= n)
                return;

            T acc = T{0};
            for (std::size_t p = 0; p < k; ++p)
                acc += lhs[row * k + p] * rhs[p * n + col];

            output[row * n + col] = acc;
        }

        /**
         * @brief Shared-memory tiled kernel (one element per thread) that cuts
         *        global reads by `TILE`x; kept for benchmarking and comparison
         *        against register-tiled kernels.
         * @note Unused in the project (not called by `matmul_2d` or
         *       `matmul_batched`).
         * @tparam T Scalar element type.
         * @tparam TILE Square shared-memory tile dimension.
         * @param lhs Device pointer to contiguous `(m, k)` left operand.
         * @param rhs Device pointer to contiguous `(k, n)` right operand.
         * @param output Device pointer to contiguous `(m, n)` output.
         * @param m Number of rows in @p lhs and @p output.
         * @param k Shared inner dimension.
         * @param n Number of columns in @p rhs and @p output.
         */
        template <typename T, unsigned int TILE>
        __global__ void matmul_tiled(const T* LIGHTER_RESTRICT lhs,
                                     const T* LIGHTER_RESTRICT rhs,
                                     T* LIGHTER_RESTRICT output, std::size_t m,
                                     std::size_t k, std::size_t n)
        {
            __shared__ T tile_lhs[TILE][TILE];
            __shared__ T tile_rhs[TILE][TILE];

            const std::size_t col = blockIdx.x * TILE + threadIdx.x;
            const std::size_t row = blockIdx.y * TILE + threadIdx.y;

            T acc = T{0};
            for (std::size_t k0 = 0; k0 < k; k0 += TILE)
            {
                const std::size_t lhs_col = k0 + threadIdx.x;
                const std::size_t rhs_row = k0 + threadIdx.y;

                // Load tiles into shared memory
                tile_lhs[threadIdx.y][threadIdx.x] =
                    (row < m && lhs_col < k) ? lhs[row * k + lhs_col] : T{0};
                tile_rhs[threadIdx.y][threadIdx.x] =
                    (rhs_row < k && col < n) ? rhs[rhs_row * n + col] : T{0};

                // Wait until tiles are loaded
                __syncthreads();

                for (unsigned int t = 0; t < TILE; ++t)
                    acc += tile_lhs[threadIdx.y][t] * tile_rhs[t][threadIdx.x];

                // Wait until accumulation is done to overwrite shared memory
                __syncthreads();
            }

            if (row < m && col < n)
                output[row * n + col] = acc;
        }

        /**
         * @brief Cooperatively loads a `ROWS x COLS` global tile into shared
         *        memory with zero-padding for out-of-bounds elements so the
         *        inner compute loop needs no boundary checks.
         * @tparam T Scalar element type.
         * @tparam ROWS Number of rows in the tile.
         * @tparam COLS Number of columns in the tile.
         * @param src Source global matrix pointer.
         * @param dst Destination shared-memory tile.
         * @param g_row_base Starting row in @p src.
         * @param g_col_base Starting column in @p src.
         * @param src_rows Total rows in @p src.
         * @param src_cols Total columns (row stride) in @p src.
         * @param tid Flat thread ID within the block.
         * @param num_threads Total threads in the block.
         */
        template <typename T, unsigned int ROWS, unsigned int COLS>
        __device__ __forceinline__ void
        load_tile(const T* LIGHTER_RESTRICT src, T (&dst)[ROWS][COLS],
                  std::size_t g_row_base, std::size_t g_col_base,
                  std::size_t src_rows, std::size_t src_cols, unsigned int tid,
                  unsigned int num_threads)
        {
            for (unsigned int idx = tid; idx < ROWS * COLS; idx += num_threads)
            {
                const unsigned int r = idx / COLS;
                const unsigned int c = idx % COLS;
                const std::size_t g_row = g_row_base + r;
                const std::size_t g_col = g_col_base + c;
                dst[r][c] = (g_row < src_rows && g_col < src_cols) ?
                                src[g_row * src_cols + g_col] :
                                T{0};
            }
        }

        /**
         * @brief Cooperatively loads a `ROWS x COLS` global tile into shared
         *        memory in transposed `[COLS][ROWS]` layout so global reads
         *        stay coalesced while subsequent inner-loop reads of `lhs`
         *        become contiguous.
         * @tparam T Scalar element type.
         * @tparam ROWS Number of rows in the source tile.
         * @tparam COLS Number of columns in the source tile.
         * @param src Source global matrix pointer.
         * @param dst Destination transposed shared-memory tile `[COLS][ROWS]`.
         * @param g_row_base Starting row in @p src.
         * @param g_col_base Starting column in @p src.
         * @param src_rows Total rows in @p src.
         * @param src_cols Total columns (row stride) in @p src.
         * @param tid Flat thread ID within the block.
         * @param num_threads Total threads in the block.
         */
        template <typename T, unsigned int ROWS, unsigned int COLS>
        __device__ __forceinline__ void
        load_tile_transposed(const T* LIGHTER_RESTRICT src,
                             T (&dst)[COLS][ROWS], std::size_t g_row_base,
                             std::size_t g_col_base, std::size_t src_rows,
                             std::size_t src_cols, unsigned int tid,
                             unsigned int num_threads)
        {
            for (unsigned int idx = tid; idx < ROWS * COLS; idx += num_threads)
            {
                const unsigned int r = idx / COLS;
                const unsigned int c = idx % COLS;
                const std::size_t g_row = g_row_base + r;
                const std::size_t g_col = g_col_base + c;
                dst[c][r] = (g_row < src_rows && g_col < src_cols) ?
                                src[g_row * src_cols + g_col] :
                                T{0};
            }
        }

        /**
         * @brief Accumulates `BK` outer products of each thread's `TM` rows
         *        and `TN` columns into `acc` in registers, reusing `TM + TN`
         *        shared-memory loads across `TM * TN` FMAs.
         * @tparam T Scalar element type.
         * @tparam BM Block tile row dimension.
         * @tparam BN Block tile column dimension.
         * @tparam BK Shared-memory inner tile dimension.
         * @tparam TM Per-thread output rows.
         * @tparam TN Per-thread output columns.
         * @param tile_lhs Transposed `[BK][BM]` left shared-memory tile.
         * @param tile_rhs Row-major `[BK][BN]` right shared-memory tile.
         * @param acc Per-thread `[TM][TN]` register accumulator.
         */
        template <typename T, unsigned int BM, unsigned int BN, unsigned int BK,
                  unsigned int TM, unsigned int TN>
        __device__ __forceinline__ void
        outer_product_accumulate(const T (&tile_lhs)[BK][BM],
                                 const T (&tile_rhs)[BK][BN], T (&acc)[TM][TN])
        {
            T reg_lhs[TM];
            T reg_rhs[TN];

            for (unsigned int t = 0; t < BK; ++t)
            {
                for (unsigned int r = 0; r < TM; ++r)
                    reg_lhs[r] = tile_lhs[t][threadIdx.y * TM + r];
                for (unsigned int c = 0; c < TN; ++c)
                    reg_rhs[c] = tile_rhs[t][threadIdx.x * TN + c];

                for (unsigned int r = 0; r < TM; ++r)
                    for (unsigned int c = 0; c < TN; ++c)
                        acc[r][c] += reg_lhs[r] * reg_rhs[c];
            }
        }

        /**
         * @brief Writes each thread's `TM x TN` register accumulator back to
         *        global `output` once after the `k` loop, guarding boundary
         *        elements.
         * @tparam T Scalar element type.
         * @tparam BM Block tile row dimension.
         * @tparam BN Block tile column dimension.
         * @tparam TM Per-thread output rows.
         * @tparam TN Per-thread output columns.
         * @param acc Per-thread `[TM][TN]` register accumulator.
         * @param output Device pointer to contiguous `(m, n)` output.
         * @param m Number of rows in @p output.
         * @param n Number of columns in @p output.
         */
        template <typename T, unsigned int BM, unsigned int BN, unsigned int TM,
                  unsigned int TN>
        __device__ __forceinline__ void
        store_register_tile(const T (&acc)[TM][TN], T* LIGHTER_RESTRICT output,
                            std::size_t m, std::size_t n)
        {
            for (unsigned int r = 0; r < TM; ++r)
            {
                const std::size_t g_row =
                    blockIdx.y * BM + threadIdx.y * TM + r;
                for (unsigned int c = 0; c < TN; ++c)
                {
                    const std::size_t g_col =
                        blockIdx.x * BN + threadIdx.x * TN + c;
                    if (g_row < m && g_col < n)
                        output[g_row * n + g_col] = acc[r][c];
                }
            }
        }

        /**
         * @brief Generic 2-D register-tiled kernel used as the fallback for
         *        non-`float` dtypes, unaligned pointers, or dimensions where
         *        `k` or `n` is not divisible by 4.
         * @tparam T Scalar element type.
         * @tparam BM Block tile row dimension.
         * @tparam BN Block tile column dimension.
         * @tparam BK Shared-memory inner tile dimension.
         * @tparam TM Per-thread output rows.
         * @tparam TN Per-thread output columns.
         * @param lhs Device pointer to contiguous `(m, k)` left operand.
         * @param rhs Device pointer to contiguous `(k, n)` right operand.
         * @param output Device pointer to contiguous `(m, n)` output.
         * @param m Number of rows in @p lhs and @p output.
         * @param k Shared inner dimension.
         * @param n Number of columns in @p rhs and @p output.
         */
        template <typename T, unsigned int BM, unsigned int BN, unsigned int BK,
                  unsigned int TM, unsigned int TN>
        __global__ void matmul_register_tiled(const T* LIGHTER_RESTRICT lhs,
                                              const T* LIGHTER_RESTRICT rhs,
                                              T* LIGHTER_RESTRICT output,
                                              std::size_t m, std::size_t k,
                                              std::size_t n)
        {
            // Store tile_lhs transposed [BK][BM] so inner reads are contiguous
            __shared__ T tile_lhs[BK][BM];
            __shared__ T tile_rhs[BK][BN];

            T acc[TM][TN]{};
            const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const unsigned int num_threads = blockDim.x * blockDim.y;

            for (std::size_t k0 = 0; k0 < k; k0 += BK)
            {
                load_tile_transposed<T, BM, BK>(lhs, tile_lhs, blockIdx.y * BM,
                                                k0, m, k, tid, num_threads);
                load_tile<T, BK, BN>(rhs, tile_rhs, k0, blockIdx.x * BN, k, n,
                                     tid, num_threads);

                __syncthreads();
                outer_product_accumulate(tile_lhs, tile_rhs, acc);
                __syncthreads();
            }

            store_register_tile<T, BM, BN, TM, TN>(acc, output, m, n);
        }

        /**
         * @brief Vectorized `float4` (`LDG.E.128`) global-to-shared tile loader
         *        for non-transposed tiles (`rhs`), cutting global load
         *        instruction count by 4x. Requires 16-byte alignment and
         *        `COLS % 4 == 0`.
         * @tparam ROWS Number of rows in the tile.
         * @tparam COLS Number of columns in the tile (multiple of 4).
         * @param src Source global matrix pointer.
         * @param dst Destination shared-memory tile.
         * @param g_row_base Starting row in @p src.
         * @param g_col_base Starting column in @p src.
         * @param src_rows Total rows in @p src.
         * @param src_cols Total columns (row stride) in @p src.
         * @param tid Flat thread ID within the block.
         * @param num_threads Total threads in the block.
         */
        template <unsigned int ROWS, unsigned int COLS>
        __device__ __forceinline__ void
        load_tile_float4(const float* LIGHTER_RESTRICT src,
                         float (&dst)[ROWS][COLS], std::size_t g_row_base,
                         std::size_t g_col_base, std::size_t src_rows,
                         std::size_t src_cols, unsigned int tid,
                         unsigned int num_threads)
        {
            static_assert(COLS % 4 == 0, "COLS must be a multiple of 4");
            constexpr unsigned int vec_cols = COLS / 4;
            for (unsigned int idx = tid; idx < ROWS * vec_cols;
                 idx += num_threads)
            {
                const unsigned int r = idx / vec_cols;
                const unsigned int c = (idx % vec_cols) * 4;
                const std::size_t g_row = g_row_base + r;
                const std::size_t g_col = g_col_base + c;
                const float4 v = (g_row < src_rows && g_col < src_cols) ?
                                     *reinterpret_cast<const float4*>(
                                         src + g_row * src_cols + g_col) :
                                     make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&dst[r][c]) = v;
            }
        }

        /**
         * @brief Vectorized `float4` (`LDG.E.128`) loader that unpacks each
         *        128-bit global load into transposed `[COLS][ROWS]` shared
         *        memory for `lhs`. Requires 16-byte alignment and
         *        `COLS % 4 == 0`.
         * @tparam ROWS Number of rows in the source tile.
         * @tparam COLS Number of columns in the source tile (multiple of 4).
         * @param src Source global matrix pointer.
         * @param dst Destination transposed shared-memory tile `[COLS][ROWS]`.
         * @param g_row_base Starting row in @p src.
         * @param g_col_base Starting column in @p src.
         * @param src_rows Total rows in @p src.
         * @param src_cols Total columns (row stride) in @p src.
         * @param tid Flat thread ID within the block.
         * @param num_threads Total threads in the block.
         */
        template <unsigned int ROWS, unsigned int COLS>
        __device__ __forceinline__ void load_tile_transposed_float4(
            const float* LIGHTER_RESTRICT src, float (&dst)[COLS][ROWS],
            std::size_t g_row_base, std::size_t g_col_base,
            std::size_t src_rows, std::size_t src_cols, unsigned int tid,
            unsigned int num_threads)
        {
            static_assert(COLS % 4 == 0, "COLS must be a multiple of 4");
            constexpr unsigned int vec_cols = COLS / 4;
            for (unsigned int idx = tid; idx < ROWS * vec_cols;
                 idx += num_threads)
            {
                const unsigned int r = idx / vec_cols;
                const unsigned int c = (idx % vec_cols) * 4;
                const std::size_t g_row = g_row_base + r;
                const std::size_t g_col = g_col_base + c;
                const float4 v = (g_row < src_rows && g_col < src_cols) ?
                                     *reinterpret_cast<const float4*>(
                                         src + g_row * src_cols + g_col) :
                                     make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                dst[c + 0][r] = v.x;
                dst[c + 1][r] = v.y;
                dst[c + 2][r] = v.z;
                dst[c + 3][r] = v.w;
            }
        }

        /**
         * @brief Vectorized `float4` (`STG.E.128`) store of each thread's
         *        `TM x TN` register tile to global `output`, cutting global
         *        store instructions by 4x. Requires 16-byte alignment and
         *        `TN % 4 == 0`.
         * @tparam BM Block tile row dimension.
         * @tparam BN Block tile column dimension.
         * @tparam TM Per-thread output rows.
         * @tparam TN Per-thread output columns (multiple of 4).
         * @param acc Per-thread `[TM][TN]` register accumulator.
         * @param output Device pointer to contiguous `(m, n)` output.
         * @param m Number of rows in @p output.
         * @param n Number of columns in @p output.
         */
        template <unsigned int BM, unsigned int BN, unsigned int TM,
                  unsigned int TN>
        __device__ __forceinline__ void
        store_register_tile_float4(const float (&acc)[TM][TN],
                                   float* LIGHTER_RESTRICT output,
                                   std::size_t m, std::size_t n)
        {
            static_assert(TN % 4 == 0, "TN must be a multiple of 4");
            for (unsigned int r = 0; r < TM; ++r)
            {
                const std::size_t g_row =
                    blockIdx.y * BM + threadIdx.y * TM + r;
                if (g_row >= m)
                    continue;
                for (unsigned int c = 0; c < TN; c += 4)
                {
                    const std::size_t g_col =
                        blockIdx.x * BN + threadIdx.x * TN + c;
                    if (g_col < n)
                    {
                        const float4 v =
                            make_float4(acc[r][c + 0], acc[r][c + 1],
                                        acc[r][c + 2], acc[r][c + 3]);
                        *reinterpret_cast<float4*>(output + g_row * n + g_col) =
                            v;
                    }
                }
            }
        }

        /**
         * @brief Variant of `outer_product_accumulate` using explicit `float4`
         *        (`LDS.128`) shared-memory loads. Faster for small register
         *        tiles (`TM <= 4 && TN <= 4`), where register pressure and bank
         *        conflicts remain low.
         * @tparam BM Block tile row dimension.
         * @tparam BN Block tile column dimension.
         * @tparam BK Shared-memory inner tile dimension.
         * @tparam TM Per-thread output rows (multiple of 4).
         * @tparam TN Per-thread output columns (multiple of 4).
         * @param tile_lhs Transposed `[BK][BM]` left shared-memory tile.
         * @param tile_rhs Row-major `[BK][BN]` right shared-memory tile.
         * @param acc Per-thread `[TM][TN]` register accumulator.
         */
        template <unsigned int BM, unsigned int BN, unsigned int BK,
                  unsigned int TM, unsigned int TN>
        __device__ __forceinline__ void
        outer_product_accumulate_float4(const float (&tile_lhs)[BK][BM],
                                        const float (&tile_rhs)[BK][BN],
                                        float (&acc)[TM][TN])
        {
            static_assert(TM % 4 == 0, "TM must be a multiple of 4");
            static_assert(TN % 4 == 0, "TN must be a multiple of 4");

            float reg_lhs[TM];
            float reg_rhs[TN];

            for (unsigned int t = 0; t < BK; ++t)
            {
                for (unsigned int r = 0; r < TM; r += 4)
                    *reinterpret_cast<float4*>(&reg_lhs[r]) =
                        *reinterpret_cast<const float4*>(
                            &tile_lhs[t][threadIdx.y * TM + r]);
                for (unsigned int c = 0; c < TN; c += 4)
                    *reinterpret_cast<float4*>(&reg_rhs[c]) =
                        *reinterpret_cast<const float4*>(
                            &tile_rhs[t][threadIdx.x * TN + c]);

                for (unsigned int r = 0; r < TM; ++r)
                    for (unsigned int c = 0; c < TN; ++c)
                        acc[r][c] += reg_lhs[r] * reg_rhs[c];
            }
        }

        /**
         * @brief `float4`-vectorized register-tiled kernel. Requires 16-byte
         *        aligned pointers, `k % 4 == 0`, and `n % 4 == 0`.
         * @tparam BM Block tile row dimension.
         * @tparam BN Block tile column dimension.
         * @tparam BK Shared-memory inner tile dimension.
         * @tparam TM Per-thread output rows.
         * @tparam TN Per-thread output columns.
         * @param lhs Device pointer to contiguous `(m, k)` left operand.
         * @param rhs Device pointer to contiguous `(k, n)` right operand.
         * @param output Device pointer to contiguous `(m, n)` output.
         * @param m Number of rows in @p lhs and @p output.
         * @param k Shared inner dimension.
         * @param n Number of columns in @p rhs and @p output.
         */
        template <unsigned int BM, unsigned int BN, unsigned int BK,
                  unsigned int TM, unsigned int TN>
        __global__ void matmul_register_tiled_float4(
            const float* LIGHTER_RESTRICT lhs,
            const float* LIGHTER_RESTRICT rhs, float* LIGHTER_RESTRICT output,
            std::size_t m, std::size_t k, std::size_t n)
        {
            __shared__ float tile_lhs[BK][BM];
            __shared__ float tile_rhs[BK][BN];

            float acc[TM][TN]{};
            const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const unsigned int num_threads = blockDim.x * blockDim.y;

            for (std::size_t k0 = 0; k0 < k; k0 += BK)
            {
                load_tile_transposed_float4<BM, BK>(
                    lhs, tile_lhs, blockIdx.y * BM, k0, m, k, tid, num_threads);
                load_tile_float4<BK, BN>(rhs, tile_rhs, k0, blockIdx.x * BN, k,
                                         n, tid, num_threads);

                __syncthreads();

                if constexpr (TM <= 4 && TN <= 4)
                    outer_product_accumulate_float4(tile_lhs, tile_rhs, acc);
                else
                    outer_product_accumulate(tile_lhs, tile_rhs, acc);

                __syncthreads();
            }

            store_register_tile_float4<BM, BN, TM, TN>(acc, output, m, n);
        }

        /**
         * @brief Generic batched register-tiled kernel mapping one batch slice
         *        per `blockIdx.z`.
         * @tparam T Scalar element type.
         * @tparam BM Block tile row dimension.
         * @tparam BN Block tile column dimension.
         * @tparam BK Shared-memory inner tile dimension.
         * @tparam TM Per-thread output rows.
         * @tparam TN Per-thread output columns.
         * @param lhs Device pointer to base `lhs` storage.
         * @param rhs Device pointer to base `rhs` storage.
         * @param output Device pointer to contiguous `(batch_count, m, n)`
         *               output.
         * @param m Number of rows per matrix slice.
         * @param k Shared inner dimension per slice.
         * @param n Number of columns per matrix slice.
         * @param batch_offset_calc Offset calculator mapping batch index to
         *                          `{lhs_off, rhs_off}` element offsets.
         * @param batch_base Starting batch index for this chunked launch.
         */
        template <typename T, unsigned int BM, unsigned int BN, unsigned int BK,
                  unsigned int TM, unsigned int TN>
        __global__ void matmul_register_tiled_batched(
            const T* LIGHTER_RESTRICT lhs, const T* LIGHTER_RESTRICT rhs,
            T* LIGHTER_RESTRICT output, std::size_t m, std::size_t k,
            std::size_t n,
            lighter::detail::OffsetCalculator<2> batch_offset_calc,
            std::size_t batch_base)
        {
            const std::size_t b = batch_base + blockIdx.z;
            const auto [lhs_off, rhs_off] = batch_offset_calc(b);
            lhs += lhs_off;
            rhs += rhs_off;
            output += b * (m * n);

            __shared__ T tile_lhs[BK][BM];
            __shared__ T tile_rhs[BK][BN];

            T acc[TM][TN]{};
            const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const unsigned int num_threads = blockDim.x * blockDim.y;

            for (std::size_t k0 = 0; k0 < k; k0 += BK)
            {
                load_tile_transposed<T, BM, BK>(lhs, tile_lhs, blockIdx.y * BM,
                                                k0, m, k, tid, num_threads);
                load_tile<T, BK, BN>(rhs, tile_rhs, k0, blockIdx.x * BN, k, n,
                                     tid, num_threads);

                __syncthreads();
                outer_product_accumulate(tile_lhs, tile_rhs, acc);
                __syncthreads();
            }

            store_register_tile<T, BM, BN, TM, TN>(acc, output, m, n);
        }

        /**
         * @brief Batched `float4`-vectorized register-tiled kernel mapping one
         *        batch slice per `blockIdx.z`. Requires 16-byte aligned slice
         *        pointers, `k % 4 == 0`, and `n % 4 == 0`.
         * @tparam BM Block tile row dimension.
         * @tparam BN Block tile column dimension.
         * @tparam BK Shared-memory inner tile dimension.
         * @tparam TM Per-thread output rows.
         * @tparam TN Per-thread output columns.
         * @param lhs Device pointer to base `lhs` storage.
         * @param rhs Device pointer to base `rhs` storage.
         * @param output Device pointer to contiguous `(batch_count, m, n)`
         *               output.
         * @param m Number of rows per matrix slice.
         * @param k Shared inner dimension per slice.
         * @param n Number of columns per matrix slice.
         * @param batch_offset_calc Offset calculator mapping batch index to
         *                          `{lhs_off, rhs_off}` element offsets.
         * @param batch_base Starting batch index for this chunked launch.
         */
        template <unsigned int BM, unsigned int BN, unsigned int BK,
                  unsigned int TM, unsigned int TN>
        __global__ void matmul_register_tiled_float4_batched(
            const float* LIGHTER_RESTRICT lhs,
            const float* LIGHTER_RESTRICT rhs, float* LIGHTER_RESTRICT output,
            std::size_t m, std::size_t k, std::size_t n,
            lighter::detail::OffsetCalculator<2> batch_offset_calc,
            std::size_t batch_base)
        {
            const std::size_t b = batch_base + blockIdx.z;
            const auto [lhs_off, rhs_off] = batch_offset_calc(b);
            lhs += lhs_off;
            rhs += rhs_off;
            output += b * (m * n);

            __shared__ float tile_lhs[BK][BM];
            __shared__ float tile_rhs[BK][BN];

            float acc[TM][TN]{};
            const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const unsigned int num_threads = blockDim.x * blockDim.y;

            for (std::size_t k0 = 0; k0 < k; k0 += BK)
            {
                load_tile_transposed_float4<BM, BK>(
                    lhs, tile_lhs, blockIdx.y * BM, k0, m, k, tid, num_threads);
                load_tile_float4<BK, BN>(rhs, tile_rhs, k0, blockIdx.x * BN, k,
                                         n, tid, num_threads);

                __syncthreads();
                if constexpr (TM <= 4 && TN <= 4)
                    outer_product_accumulate_float4(tile_lhs, tile_rhs, acc);
                else
                    outer_product_accumulate(tile_lhs, tile_rhs, acc);
                __syncthreads();
            }

            store_register_tile_float4<BM, BN, TM, TN>(acc, output, m, n);
        }

        inline bool is_aligned_16(const void* ptr) noexcept
        {
            return (reinterpret_cast<std::uintptr_t>(ptr) % 16) == 0;
        }

        template <typename T>
        inline bool can_use_float4(const T* lhs, const T* rhs, const T* output,
                                   std::size_t k, std::size_t n) noexcept
        {
            if constexpr (std::is_same_v<T, float>)
                return (k % 4 == 0) && (n % 4 == 0) && is_aligned_16(lhs) &&
                       is_aligned_16(rhs) && is_aligned_16(output);
            else
                return false;
        }

        template <unsigned int BM, unsigned int BN, unsigned int BK,
                  unsigned int TM, unsigned int TN>
        inline void launch_2d_float4(const float* LIGHTER_RESTRICT lhs,
                                     const float* LIGHTER_RESTRICT rhs,
                                     float* LIGHTER_RESTRICT output,
                                     std::size_t m, std::size_t k,
                                     std::size_t n)
        {
            const dim3 block(BN / TN, BM / TM);
            const dim3 grid((static_cast<unsigned int>(n) + BN - 1) / BN,
                            (static_cast<unsigned int>(m) + BM - 1) / BM);
            matmul_register_tiled_float4<BM, BN, BK, TM, TN>
                <<<grid, block>>>(lhs, rhs, output, m, k, n);
        }

        template <unsigned int BM, unsigned int BN, unsigned int BK,
                  unsigned int TM, unsigned int TN>
        inline void launch_batched_float4(
            const float* LIGHTER_RESTRICT lhs,
            const float* LIGHTER_RESTRICT rhs, float* LIGHTER_RESTRICT output,
            std::size_t m, std::size_t k, std::size_t n,
            lighter::detail::OffsetCalculator<2> batch_offset_calc,
            std::size_t batch_base, unsigned int chunk)
        {
            const dim3 block(BN / TN, BM / TM);
            const dim3 grid((static_cast<unsigned int>(n) + BN - 1) / BN,
                            (static_cast<unsigned int>(m) + BM - 1) / BM,
                            chunk);
            matmul_register_tiled_float4_batched<BM, BN, BK, TM, TN>
                <<<grid, block>>>(lhs, rhs, output, m, k, n, batch_offset_calc,
                                  batch_base);
        }

        template <typename T, unsigned int BM, unsigned int BN, unsigned int BK,
                  unsigned int TM, unsigned int TN>
        inline void launch_batched_generic(
            const T* LIGHTER_RESTRICT lhs, const T* LIGHTER_RESTRICT rhs,
            T* LIGHTER_RESTRICT output, std::size_t m, std::size_t k,
            std::size_t n,
            lighter::detail::OffsetCalculator<2> batch_offset_calc,
            std::size_t batch_base, unsigned int chunk)
        {
            const dim3 block(BN / TN, BM / TM);
            const dim3 grid((static_cast<unsigned int>(n) + BN - 1) / BN,
                            (static_cast<unsigned int>(m) + BM - 1) / BM,
                            chunk);
            matmul_register_tiled_batched<T, BM, BN, BK, TM, TN>
                <<<grid, block>>>(lhs, rhs, output, m, k, n, batch_offset_calc,
                                  batch_base);
        }
    } // namespace detail

    /**
     * @brief Computes row-major contiguous 2-D matrix multiplication on CUDA:
     *        `output = lhs @ rhs`.
     *
     * Dispatches to the `float4`-vectorized register-tiled kernel for aligned
     * `float` matrices with `k % 4 == 0` and `n % 4 == 0` (choosing `128x128`
     * tiles for very large matrices and `64x64` otherwise), and falls back to
     * the generic scalar register-tiled kernel for all other types/shapes.
     *
     * \f[
     *   C_{i,j} = \sum_{p=0}^{K-1} A_{i,p}\, B_{p,j}
     * \f]
     *
     * @tparam T Scalar element type.
     * @param lhs Device pointer to contiguous row-major matrix of shape
     *            `(m, k)`.
     * @param rhs Device pointer to contiguous row-major matrix of shape
     *            `(k, n)`.
     * @param output Device pointer to contiguous row-major matrix of shape
     *               `(m, n)`. The kernel overwrites every element (caller does
     *               not need to zero-initialize @p output).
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
            cudaMemset(output, 0, m * n * sizeof(T));
            return;
        }

        if constexpr (std::is_same_v<T, float>)
        {
            if (detail::can_use_float4(lhs, rhs, output, k, n))
            {
                if (m >= constants::matmul_large_tile_threshold &&
                    n >= constants::matmul_large_tile_threshold)
                    detail::launch_2d_float4<
                        constants::matmul_bm_128, constants::matmul_bn_128,
                        constants::matmul_bk_128, constants::matmul_tm_128,
                        constants::matmul_tn_128>(lhs, rhs, output, m, k, n);
                else
                    detail::launch_2d_float4<
                        constants::matmul_bm_64, constants::matmul_bn_64,
                        constants::matmul_bk_64, constants::matmul_tm_64,
                        constants::matmul_tn_64>(lhs, rhs, output, m, k, n);
                return;
            }
        }

        constexpr unsigned int bm = constants::matmul_bm_64;
        constexpr unsigned int bn = constants::matmul_bn_64;
        constexpr unsigned int bk = constants::matmul_bk_64;
        constexpr unsigned int tm = constants::matmul_tm_64;
        constexpr unsigned int tn = constants::matmul_tn_64;
        const dim3 block(bn / tn, bm / tm);
        const dim3 grid((static_cast<unsigned int>(n) + bn - 1) / bn,
                        (static_cast<unsigned int>(m) + bm - 1) / bm);
        detail::matmul_register_tiled<T, bm, bn, bk, tm, tn>
            <<<grid, block>>>(lhs, rhs, output, m, k, n);
    }

    /**
     * @brief Computes batched row-major contiguous matrix multiplication on
     *        CUDA using `grid.z` to minimize kernel launch overhead.
     *
     * Automatically chunks launches when `batch_count` exceeds CUDA's
     * `maxGridSize[2]` (65,535).
     *
     * @tparam T Scalar element type.
     * @param lhs Device pointer to base `lhs` storage.
     * @param rhs Device pointer to base `rhs` storage.
     * @param output Device pointer to contiguous `(batch_count, m, n)` output.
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
            cudaMemset(output, 0, batch_count * m * n * sizeof(T));
            return;
        }
        if (batch_count == 1)
        {
            const auto [lhs_off, rhs_off] = batch_offset_calc(0);
            matmul_2d<T>(lhs + lhs_off, rhs + rhs_off, output, m, k, n);
            return;
        }

        constexpr std::size_t max_grid_z = 65535;
        const bool use_vec4 = detail::can_use_float4(lhs, rhs, output, k, n);
        const bool use_large = m >= constants::matmul_large_tile_threshold &&
                               n >= constants::matmul_large_tile_threshold;

        for (std::size_t batch_base = 0; batch_base < batch_count;
             batch_base += max_grid_z)
        {
            const unsigned int chunk = static_cast<unsigned int>(
                (batch_count - batch_base) < max_grid_z ?
                    (batch_count - batch_base) :
                    max_grid_z);

            if constexpr (std::is_same_v<T, float>)
            {
                if (use_vec4)
                {
                    if (use_large)
                        detail::launch_batched_float4<
                            constants::matmul_bm_128, constants::matmul_bn_128,
                            constants::matmul_bk_128, constants::matmul_tm_128,
                            constants::matmul_tn_128>(lhs, rhs, output, m, k, n,
                                                      batch_offset_calc,
                                                      batch_base, chunk);
                    else
                        detail::launch_batched_float4<
                            constants::matmul_bm_64, constants::matmul_bn_64,
                            constants::matmul_bk_64, constants::matmul_tm_64,
                            constants::matmul_tn_64>(lhs, rhs, output, m, k, n,
                                                     batch_offset_calc,
                                                     batch_base, chunk);
                    continue;
                }
            }

            detail::launch_batched_generic<
                T, constants::matmul_bm_64, constants::matmul_bn_64,
                constants::matmul_bk_64, constants::matmul_tm_64,
                constants::matmul_tn_64>(lhs, rhs, output, m, k, n,
                                         batch_offset_calc, batch_base, chunk);
        }
    }
} // namespace lighter::cuda
