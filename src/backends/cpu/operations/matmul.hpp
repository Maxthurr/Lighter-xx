/**
 * @file matmul.hpp
 * @brief CPU backend interface for matrix multiplication kernels.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>

namespace lighter::cpu
{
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
} // namespace lighter::cpu
