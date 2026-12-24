/**
 * @file matmul.cuh
 * @brief CUDA backend interface for matrix multiplication kernels.
 */

#pragma once

#include "backends/cuda/constants.cuh"
#include "backends/cuda/utils/device_utils.cuh"

#include <cstddef>
#include <cuda_runtime.h>

namespace lighter::cuda
{
    namespace detail
    {
        template <typename T>
        __global__ void matmul_ikj(const T* lhs, const T* rhs, T* output,
                                   std::size_t m, std::size_t k, std::size_t n)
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

        template <typename T, unsigned int TILE>
        __global__ void matmul_tiled(const T* lhs, const T* rhs, T* output,
                                     std::size_t m, std::size_t k,
                                     std::size_t n)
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

                __syncthreads(); // Wait until tiles are loaded

                for (unsigned int t = 0; t < TILE; ++t)
                    acc += tile_lhs[threadIdx.y][t] * tile_rhs[t][threadIdx.x];

                __syncthreads(); // Wait until accumulation is done to overwrite
                                 // shared memory
            }

            if (row < m && col < n)
                output[row * n + col] = acc;
        }
    } // namespace detail

    /**
     * @brief Computes row-major contiguous 2-D matrix multiplication on CUDA:
     *        `output = lhs @ rhs`.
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
    void matmul_2d(const T* lhs, const T* rhs, T* output, std::size_t m,
                   std::size_t k, std::size_t n)
    {
        if (m == 0 || n == 0)
            return;
        if (k == 0)
        {
            cudaMemset(output, 0, m * n * sizeof(T));
            return;
        }

        constexpr unsigned int tile = 16;
        const dim3 block(tile, tile);
        const dim3 grid((static_cast<unsigned int>(n) + block.x - 1) / block.x,
                        (static_cast<unsigned int>(m) + block.y - 1) / block.y);

        detail::matmul_tiled<T, tile><<<grid, block>>>(lhs, rhs, output, m, k,
                                                       n);
    }
} // namespace lighter::cuda
