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
        // TODO: Define your CUDA matmul kernel(s) and launcher here
        //       (start with 1 thread per output element, then try
        //       shared-memory tiling!).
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
        // TODO: Launch your CUDA matmul kernel here.
        (void)lhs;
        (void)rhs;
        (void)output;
        (void)m;
        (void)k;
        (void)n;
    }
} // namespace lighter::cuda
