/**
 * @file linalg.hpp
 * @brief Linear algebra operations on Tensors.
 */

#pragma once

#include <lighter/core/tensor.hpp>

namespace lighter
{
    /**
     * @brief Computes the matrix product of two tensors.
     * @param lhs Left operand tensor.
     * @param rhs Right operand tensor.
     * @return A newly allocated tensor containing the matrix product with the
     *         promoted dtype (@ref dtype::promote_types) and the operands'
     *         device.
     * @throws std::invalid_argument If the operands are on different devices,
     *         have rank 0, have a boolean dtype, or have incompatible inner or
     *         batch dimensions.
     *
     * \f[
     *   C_{i,j} = \sum_{p=0}^{K-1} A_{i,p}\, B_{p,j}
     * \f]
     *
     * Shape rules (starting with 2-D, extensible to 1-D and batched):
     * - **2-D × 2-D:** `(M, K) @ (K, N) -> (M, N)`.
     * - **1-D × 1-D:** dot product `(K) @ (K) -> ()`.
     * - **1-D × 2-D:** `(K) @ (K, N) -> (N)`.
     * - **2-D × 1-D:** `(M, K) @ (K) -> (M)`.
     * - **N-D × N-D:** broadcast leading batch dimensions, then multiply the
     *   last two dimensions `(..., M, K) @ (..., K, N) -> (..., M, N)`.
     */
    Tensor matmul(const Tensor& lhs, const Tensor& rhs);
} // namespace lighter
