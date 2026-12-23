/**
 * @file activations.hpp
 * @brief Activation functions on Tensors.
 */

#pragma once

#include <lighter/core/tensor.hpp>

namespace lighter
{
    /**
     * @brief Element-wise Rectified Linear Unit (`max(0, x)`).
     * @param input Input tensor.
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     *
     * Propagates `NaN` for floating-point operands. On backward, gradients are
     * passed through where `x > 0` and set to `0` otherwise.
     */
    Tensor relu(const Tensor& input);

    /**
     * @brief Element-wise Leaky Rectified Linear Unit (`x` if `x > 0`, else
     *        `alpha * x`).
     * @param input Input tensor.
     * @param alpha Slope applied to negative inputs (defaults to `0.01`).
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     *
     * Propagates `NaN` for floating-point operands. Returns elements unchanged
     * for `bool` and unsigned integer dtypes.
     */
    Tensor leaky_relu(const Tensor& input, double alpha = 0.01);

    /**
     * @brief Element-wise Exponential Linear Unit (`x` if `x > 0`, else
     *        `alpha * (exp(x) - 1)`).
     * @param input Input tensor.
     * @param alpha Scale applied to negative inputs (defaults to `1.0`).
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     *
     * Uses `std::expm1` for accuracy near zero and propagates `NaN` for
     * floating-point operands. Returns elements unchanged for `bool` and
     * unsigned integer dtypes.
     */
    Tensor elu(const Tensor& input, double alpha = 1.0);

    /**
     * @brief Element-wise logistic sigmoid (`1 / (1 + exp(-x))`).
     * @param input Input tensor.
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     *
     * Numerically stable across large positive and negative inputs. Non-floating
     * dtypes are evaluated via `double` and cast back to @p input's dtype.
     */
    Tensor sigmoid(const Tensor& input);
} // namespace lighter
