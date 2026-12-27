/**
 * @file comparison.hpp
 * @brief Element-wise comparison operations on Tensors.
 */

#pragma once

#include <lighter/core/tensor.hpp>

namespace lighter
{
    /**
     * @brief Tests element-wise equality of two tensors (`lhs == rhs`).
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated `DType::BOOL` tensor with the broadcasted shape
     *         and the operands' device.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * Follows IEEE 754 semantics for floating-point `NaN` (`NaN == NaN` is
     * `false`). Not differentiable.
     */
    Tensor eq(const Tensor& lhs, const Tensor& rhs);

    /**
     * @brief Tests element-wise equality of a tensor and a scalar value.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return A newly allocated `DType::BOOL` tensor with @p lhs's shape and
     *         device.
     * @throws std::invalid_argument If @p rhs cannot be represented in @p
     *         lhs's integer dtype.
     */
    Tensor eq(const Tensor& lhs, double rhs);

    /**
     * @brief Tests element-wise equality of a scalar value and a tensor.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return A newly allocated `DType::BOOL` tensor with @p rhs's shape and
     *         device.
     * @throws std::invalid_argument If @p lhs cannot be represented in @p
     *         rhs's integer dtype.
     */
    Tensor eq(double lhs, const Tensor& rhs);

    /** @brief Element-wise tensor equality (`==`). */
    inline Tensor operator==(const Tensor& lhs, const Tensor& rhs)
    {
        return eq(lhs, rhs);
    }

    /** @brief Tensor-scalar equality (`==`). */
    inline Tensor operator==(const Tensor& lhs, double rhs)
    {
        return eq(lhs, rhs);
    }

    /** @brief Scalar-tensor equality (`==`). */
    inline Tensor operator==(double lhs, const Tensor& rhs)
    {
        return eq(lhs, rhs);
    }

    /**
     * @brief Tests element-wise inequality of two tensors (`lhs != rhs`).
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated `DType::BOOL` tensor with the broadcasted shape
     *         and the operands' device.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * Follows IEEE 754 semantics for floating-point `NaN` (`NaN != NaN` is
     * `true`). Not differentiable.
     */
    Tensor ne(const Tensor& lhs, const Tensor& rhs);

    /**
     * @brief Tests element-wise inequality of a tensor and a scalar value.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return A newly allocated `DType::BOOL` tensor with @p lhs's shape and
     *         device.
     * @throws std::invalid_argument If @p rhs cannot be represented in @p
     *         lhs's integer dtype.
     */
    Tensor ne(const Tensor& lhs, double rhs);

    /**
     * @brief Tests element-wise inequality of a scalar value and a tensor.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return A newly allocated `DType::BOOL` tensor with @p rhs's shape and
     *         device.
     * @throws std::invalid_argument If @p lhs cannot be represented in @p
     *         rhs's integer dtype.
     */
    Tensor ne(double lhs, const Tensor& rhs);

    /** @brief Element-wise tensor inequality (`!=`). */
    inline Tensor operator!=(const Tensor& lhs, const Tensor& rhs)
    {
        return ne(lhs, rhs);
    }

    /** @brief Tensor-scalar inequality (`!=`). */
    inline Tensor operator!=(const Tensor& lhs, double rhs)
    {
        return ne(lhs, rhs);
    }

    /** @brief Scalar-tensor inequality (`!=`). */
    inline Tensor operator!=(double lhs, const Tensor& rhs)
    {
        return ne(lhs, rhs);
    }

    /**
     * @brief Tests element-wise less-than comparison (`lhs < rhs`).
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated `DType::BOOL` tensor with the broadcasted shape
     *         and the operands' device.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * Not differentiable.
     */
    Tensor lt(const Tensor& lhs, const Tensor& rhs);

    /** @brief Tests element-wise less-than comparison with a scalar. */
    Tensor lt(const Tensor& lhs, double rhs);

    /** @brief Tests element-wise less-than comparison of a scalar and tensor.
     */
    Tensor lt(double lhs, const Tensor& rhs);

    /** @brief Element-wise tensor less-than comparison (`<`). */
    inline Tensor operator<(const Tensor& lhs, const Tensor& rhs)
    {
        return lt(lhs, rhs);
    }

    /** @brief Tensor-scalar less-than comparison (`<`). */
    inline Tensor operator<(const Tensor& lhs, double rhs)
    {
        return lt(lhs, rhs);
    }

    /** @brief Scalar-tensor less-than comparison (`<`). */
    inline Tensor operator<(double lhs, const Tensor& rhs)
    {
        return lt(lhs, rhs);
    }

    /**
     * @brief Tests element-wise less-than-or-equal comparison (`lhs <= rhs`).
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated `DType::BOOL` tensor with the broadcasted shape
     *         and the operands' device.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * Not differentiable.
     */
    Tensor le(const Tensor& lhs, const Tensor& rhs);

    /** @brief Tests element-wise less-than-or-equal comparison with a scalar.
     */
    Tensor le(const Tensor& lhs, double rhs);

    /** @brief Tests element-wise less-than-or-equal comparison of a scalar and
     *         tensor. */
    Tensor le(double lhs, const Tensor& rhs);

    /** @brief Element-wise tensor less-than-or-equal comparison (`<=`). */
    inline Tensor operator<=(const Tensor& lhs, const Tensor& rhs)
    {
        return le(lhs, rhs);
    }

    /** @brief Tensor-scalar less-than-or-equal comparison (`<=`). */
    inline Tensor operator<=(const Tensor& lhs, double rhs)
    {
        return le(lhs, rhs);
    }

    /** @brief Scalar-tensor less-than-or-equal comparison (`<=`). */
    inline Tensor operator<=(double lhs, const Tensor& rhs)
    {
        return le(lhs, rhs);
    }

    /**
     * @brief Tests element-wise greater-than comparison (`lhs > rhs`).
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated `DType::BOOL` tensor with the broadcasted shape
     *         and the operands' device.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * Not differentiable.
     */
    Tensor gt(const Tensor& lhs, const Tensor& rhs);

    /** @brief Tests element-wise greater-than comparison with a scalar. */
    Tensor gt(const Tensor& lhs, double rhs);

    /** @brief Tests element-wise greater-than comparison of a scalar and
     *         tensor. */
    Tensor gt(double lhs, const Tensor& rhs);

    /** @brief Element-wise tensor greater-than comparison (`>`). */
    inline Tensor operator>(const Tensor& lhs, const Tensor& rhs)
    {
        return gt(lhs, rhs);
    }

    /** @brief Tensor-scalar greater-than comparison (`>`). */
    inline Tensor operator>(const Tensor& lhs, double rhs)
    {
        return gt(lhs, rhs);
    }

    /** @brief Scalar-tensor greater-than comparison (`>`). */
    inline Tensor operator>(double lhs, const Tensor& rhs)
    {
        return gt(lhs, rhs);
    }

    /**
     * @brief Tests element-wise greater-than-or-equal comparison
     *        (`lhs >= rhs`).
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated `DType::BOOL` tensor with the broadcasted shape
     *         and the operands' device.
     * @throws std::invalid_argument If the operands have different dtypes or
     *         devices, or their shapes cannot be broadcast together.
     *
     * Not differentiable.
     */
    Tensor ge(const Tensor& lhs, const Tensor& rhs);

    /** @brief Tests element-wise greater-than-or-equal comparison with a
     *         scalar. */
    Tensor ge(const Tensor& lhs, double rhs);

    /** @brief Tests element-wise greater-than-or-equal comparison of a scalar
     *         and tensor. */
    Tensor ge(double lhs, const Tensor& rhs);

    /** @brief Element-wise tensor greater-than-or-equal comparison (`>=`). */
    inline Tensor operator>=(const Tensor& lhs, const Tensor& rhs)
    {
        return ge(lhs, rhs);
    }

    /** @brief Tensor-scalar greater-than-or-equal comparison (`>=`). */
    inline Tensor operator>=(const Tensor& lhs, double rhs)
    {
        return ge(lhs, rhs);
    }

    /** @brief Scalar-tensor greater-than-or-equal comparison (`>=`). */
    inline Tensor operator>=(double lhs, const Tensor& rhs)
    {
        return ge(lhs, rhs);
    }
} // namespace lighter
