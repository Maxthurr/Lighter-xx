/**
 * @file activations.hpp
 * @brief Activation functions on Tensors.
 */

#pragma once

#include <cstddef>
#include <lighter/core/tensor.hpp>

namespace lighter
{
    /**
     * @brief Element-wise Rectified Linear Unit.
     * @param input Input tensor.
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     *
     * \f[
     *   \mathrm{ReLU}(x) = \max(0, x)
     * \f]
     *
     * Propagates `NaN` for floating-point operands. On backward, gradients are
     * passed through where \f$x > 0\f$ and set to \f$0\f$ otherwise.
     */
    Tensor relu(const Tensor& input);

    /**
     * @brief Element-wise Leaky Rectified Linear Unit.
     * @param input Input tensor.
     * @param alpha Slope applied to negative inputs (defaults to `0.01`).
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     *
     * \f[
     *   \mathrm{LeakyReLU}(x) = \begin{cases}
     *     x & \text{if } x > 0 \\
     *     \alpha x & \text{if } x \le 0
     *   \end{cases}
     * \f]
     *
     * Propagates `NaN` for floating-point operands. Returns elements unchanged
     * for `bool` and unsigned integer dtypes.
     */
    Tensor leaky_relu(const Tensor& input, double alpha = 0.01);

    /**
     * @brief Element-wise Exponential Linear Unit.
     * @param input Input tensor.
     * @param alpha Scale applied to negative inputs (defaults to `1.0`).
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     *
     * \f[
     *   \mathrm{ELU}(x) = \begin{cases}
     *     x & \text{if } x > 0 \\
     *     \alpha (e^x - 1) & \text{if } x \le 0
     *   \end{cases}
     * \f]
     *
     * Uses `std::expm1` for accuracy near zero and propagates `NaN` for
     * floating-point operands. Returns elements unchanged for `bool` and
     * unsigned integer dtypes.
     */
    Tensor elu(const Tensor& input, double alpha = 1.0);

    /**
     * @brief Element-wise logistic sigmoid.
     * @param input Input tensor.
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     *
     * \f[
     *   \sigma(x) = \frac{1}{1 + e^{-x}}
     * \f]
     *
     * Numerically stable across large positive and negative inputs.
     * Non-floating dtypes are evaluated via `double` and cast back to @p
     * input's dtype.
     */
    Tensor sigmoid(const Tensor& input);

    /**
     * @brief Applies softmax along a dimension so elements lie in \f$[0, 1]\f$
     *        and sum to \f$1\f$.
     * @param input Input tensor.
     * @param dim Dimension along which softmax is computed (supports negative
     *            indexing; defaults to `-1`).
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     * @throws std::invalid_argument If @p dim is out of range.
     *
     * \f[
     *   \mathrm{softmax}(x)_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}, \quad
     *   m = \max_j x_j
     * \f]
     *
     * Shifts each slice by its maximum along @p dim before exponentiating to
     * avoid overflow in `exp`.
     */
    Tensor softmax(const Tensor& input, std::ptrdiff_t dim = -1);

    /**
     * @brief Applies the natural logarithm of softmax along a dimension in a
     *        numerically stable way.
     * @param input Input tensor.
     * @param dim Dimension along which log-softmax is computed (supports
     *            negative indexing; defaults to `-1`).
     * @return A newly allocated tensor with the same shape, dtype, and device
     *         as @p input.
     * @throws std::invalid_argument If @p dim is out of range.
     *
     * \f[
     *   \mathrm{log\_softmax}(x)_i = (x_i - m) - \log\!\left(\sum_j e^{x_j - m}\right), \quad
     *   m = \max_j x_j
     * \f]
     *
     * Avoids underflow to `0` before taking `log` and shifts each slice by its
     * maximum along @p dim to prevent overflow in `exp`.
     */
    Tensor log_softmax(const Tensor& input, std::ptrdiff_t dim = -1);
} // namespace lighter
