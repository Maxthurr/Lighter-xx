/**
 * @file arithmetic.hpp
 * @brief Arithmetic operations on Tensors.
 */

#pragma once

#include <lighter/core/tensor.hpp>

namespace lighter
{
    /**
     * @brief Adds corresponding elements of two tensors.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated tensor with the broadcasted shape and the
     *         operands' dtype and device.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * Shapes are broadcast by aligning their trailing dimensions. Each pair
     * of dimensions must be equal or one; missing leading dimensions are
     * treated as one. The result uses the larger size in each aligned pair.
     *
     * @note The result does not track gradients, even when either operand does.
     *
     * @code{.cpp}
     * Tensor matrix({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3});
     * Tensor row({10.0f, 20.0f, 30.0f}, {3});
     * Tensor result = add(matrix, row); // shape {2, 3}
     * @endcode
     */
    Tensor add(const Tensor& lhs, const Tensor& rhs);

    /** @copydoc lighter::add */
    inline Tensor operator+(const Tensor& lhs, const Tensor& rhs)
    {
        return add(lhs, rhs);
    }

    /**
     * @brief Subtracts each element of the right operand from the left.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated tensor containing the element-wise difference.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * The operands use the same broadcasting rules as @ref add. The result
     * keeps their dtype and device.
     */
    Tensor sub(const Tensor& lhs, const Tensor& rhs);

    /** @copydoc lighter::sub */

    inline Tensor operator-(const Tensor& lhs, const Tensor& rhs)
    {
        return sub(lhs, rhs);
    }

    inline Tensor operator-(const Tensor& lhs)
    {
        return sub(Tensor::zeros_like(lhs),
                   lhs); // TODO This is just a place holder for testing, will
                         // TODO have to implement unary ops later
    }

    /**
     * @brief Multiplies corresponding elements of two tensors.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated tensor containing the element-wise product.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * The operands use the same broadcasting rules as @ref add. The result
     * keeps their dtype and device.
     */
    Tensor mul(const Tensor& lhs, const Tensor& rhs);

    /** @copydoc lighter::mul */
    inline Tensor operator*(const Tensor& lhs, const Tensor& rhs)
    {
        return mul(lhs, rhs);
    }

    /**
     * @brief Divides each element of the left operand by the right.
     * @param lhs Numerator tensor.
     * @param rhs Denominator tensor.
     * @return A newly allocated tensor containing the element-wise quotient.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * The operands use the same broadcasting rules as @ref add. The result
     * keeps their dtype and device. For integer dtypes, division follows C++
     * integer division semantics and truncates toward zero.
     */
    Tensor div(const Tensor& lhs, const Tensor& rhs);

    /** @copydoc lighter::div */
    inline Tensor operator/(const Tensor& lhs, const Tensor& rhs)
    {
        return div(lhs, rhs);
    }
} // namespace lighter
