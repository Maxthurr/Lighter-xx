/**
 * @file arithmetic.hpp
 * @brief Arithmetic operations on Tensors.
 */

#pragma once

#include <concepts>
#include <lighter/core/scalar.hpp>
#include <lighter/core/tensor.hpp>

namespace lighter
{
    /**
     * @brief Adds corresponding elements of two tensors.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated tensor with the broadcasted shape, the
     *         promoted dtype (@ref dtype::promote_types), and the operands'
     *         device.
     * @throws std::invalid_argument If the operands are on different devices,
     *         or their shapes cannot be broadcast together.
     *
     * Shapes are broadcast by aligning their trailing dimensions. Each pair
     * of dimensions must be equal or one; missing leading dimensions are
     * treated as one. The result uses the larger size in each aligned pair.
     *
     * @code{.cpp}
     * Tensor matrix({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3});
     * Tensor row({10.0f, 20.0f, 30.0f}, {3});
     * Tensor result = add(matrix, row); // shape {2, 3}
     * @endcode
     */
    Tensor add(const Tensor& lhs, const Tensor& rhs);

    /**
     * @brief Adds a scalar value to each element of a tensor.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return A newly allocated tensor with @p lhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p rhs cannot be represented in @p
     *         lhs's integer dtype.
     */
    Tensor add(const Tensor& lhs, Scalar rhs);

    /**
     * @brief Adds each element of a tensor to a scalar value.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return A newly allocated tensor with @p rhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p lhs cannot be represented in @p
     *         rhs's integer dtype.
     */
    Tensor add(Scalar lhs, const Tensor& rhs);

    /**
     * @brief Element-wise tensor addition.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return Result of @ref lighter::add(const lighter::Tensor&,const
     * lighter::Tensor&).
     */
    inline Tensor operator+(const Tensor& lhs, const Tensor& rhs)
    {
        return add(lhs, rhs);
    }

    /**
     * @brief Tensor-scalar addition.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return Result of @ref lighter::add(const lighter::Tensor&,double).
     */
    inline Tensor operator+(const Tensor& lhs, Scalar rhs)
    {
        return add(lhs, rhs);
    }

    /**
     * @brief Scalar-tensor addition.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return Result of @ref lighter::add(double,const lighter::Tensor&).
     */
    inline Tensor operator+(Scalar lhs, const Tensor& rhs)
    {
        return add(lhs, rhs);
    }

    /**
     * @brief Subtracts each element of the right operand from the left.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated tensor containing the element-wise difference.
     * @throws std::invalid_argument If the operands are on different devices,
     *         or their shapes cannot be broadcast together.
     *
     * The operands use the same broadcasting rules as
     * @ref lighter::add(const lighter::Tensor&,const lighter::Tensor&). Mixed
     * dtypes are promoted via @ref dtype::promote_types.
     */
    Tensor sub(const Tensor& lhs, const Tensor& rhs);

    /**
     * @brief Subtracts a scalar value from each element of a tensor.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return A newly allocated tensor with @p lhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p rhs cannot be represented in @p
     *         lhs's integer dtype.
     */
    Tensor sub(const Tensor& lhs, Scalar rhs);

    /**
     * @brief Subtracts each element of a tensor from a scalar value.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return A newly allocated tensor with @p rhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p lhs cannot be represented in @p
     *         rhs's integer dtype.
     */
    Tensor sub(Scalar lhs, const Tensor& rhs);

    /**
     * @brief Element-wise tensor subtraction.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return Result of @ref lighter::sub(const lighter::Tensor&,const
     * lighter::Tensor&).
     */
    inline Tensor operator-(const Tensor& lhs, const Tensor& rhs)
    {
        return sub(lhs, rhs);
    }

    /**
     * @brief Tensor-scalar subtraction.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return Result of @ref lighter::sub(const lighter::Tensor&,double).
     */
    inline Tensor operator-(const Tensor& lhs, Scalar rhs)
    {
        return sub(lhs, rhs);
    }

    /**
     * @brief Scalar-tensor subtraction.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return Result of @ref lighter::sub(double,const lighter::Tensor&).
     */
    inline Tensor operator-(Scalar lhs, const Tensor& rhs)
    {
        return sub(lhs, rhs);
    }

    /**
     * @brief Unary plus of a tensor (no-op).
     * @param input Input tensor.
     * @return @p input unchanged (shares storage and autograd metadata).
     */
    Tensor pos(const Tensor& input);

    /**
     * @brief Element-wise unary plus of a tensor.
     * @param input Input tensor.
     * @return Result of @ref lighter::pos(const lighter::Tensor&).
     */
    inline Tensor operator+(const Tensor& input)
    {
        return pos(input);
    }

    /**
     * @brief Element-wise negation of a tensor.
     * @param input Input tensor.
     * @return A newly allocated tensor with negated elements and the same
     *         shape, dtype, and device as @p input.
     */
    Tensor neg(const Tensor& input);

    /**
     * @brief Element-wise negation of a tensor.
     * @param input Input tensor.
     * @return Result of @ref lighter::neg(const lighter::Tensor&).
     */
    inline Tensor operator-(const Tensor& input)
    {
        return neg(input);
    }

    /** @brief Element-wise absolute value. */
    Tensor abs(const Tensor& input);
    /** @brief Element-wise sign (`-1`, `0`, `1`). */
    Tensor sign(const Tensor& input);

    /** @brief Element-wise floor. */
    Tensor floor(const Tensor& input);
    /** @brief Element-wise ceiling. */
    Tensor ceil(const Tensor& input);
    /** @brief Element-wise rounding to nearest integer. */
    Tensor round(const Tensor& input);
    /** @brief Element-wise truncation toward zero. */
    Tensor trunc(const Tensor& input);

    /** @brief Element-wise natural logarithm (promotes non-floating inputs to
     * `FLOAT32`). */
    Tensor log(const Tensor& input);
    /** @brief Element-wise exponential (`e^x`; promotes non-floating inputs to
     * `FLOAT32`). */
    Tensor exp(const Tensor& input);
    /** @brief Element-wise square root (promotes non-floating inputs to
     * `FLOAT32`). */
    Tensor sqrt(const Tensor& input);

    /** @brief Element-wise sine (promotes non-floating inputs to `FLOAT32`). */
    Tensor sin(const Tensor& input);
    /** @brief Element-wise cosine (promotes non-floating inputs to `FLOAT32`).
     */
    Tensor cos(const Tensor& input);
    /** @brief Element-wise hyperbolic tangent (promotes non-floating inputs to
     * `FLOAT32`). */
    Tensor tanh(const Tensor& input);

    /**
     * @brief Multiplies corresponding elements of two tensors.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated tensor containing the element-wise product.
     * @throws std::invalid_argument If the operands are on different devices,
     *         or their shapes cannot be broadcast together.
     *
     * The operands use the same broadcasting rules as
     * @ref lighter::add(const lighter::Tensor&,const lighter::Tensor&). Mixed
     * dtypes are promoted via @ref dtype::promote_types.
     */
    Tensor mul(const Tensor& lhs, const Tensor& rhs);

    /**
     * @brief Multiplies each element of a tensor by a scalar value.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return A newly allocated tensor with @p lhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p rhs cannot be represented in @p
     *         lhs's integer dtype.
     */
    Tensor mul(const Tensor& lhs, Scalar rhs);

    /**
     * @brief Multiplies a scalar value by each element of a tensor.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return A newly allocated tensor with @p rhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p lhs cannot be represented in @p
     *         rhs's integer dtype.
     */
    Tensor mul(Scalar lhs, const Tensor& rhs);

    /**
     * @brief Element-wise tensor multiplication.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return Result of @ref lighter::mul(const lighter::Tensor&,const
     * lighter::Tensor&).
     */
    inline Tensor operator*(const Tensor& lhs, const Tensor& rhs)
    {
        return mul(lhs, rhs);
    }

    /**
     * @brief Tensor-scalar multiplication.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return Result of @ref lighter::mul(const lighter::Tensor&,double).
     */
    inline Tensor operator*(const Tensor& lhs, Scalar rhs)
    {
        return mul(lhs, rhs);
    }

    /**
     * @brief Scalar-tensor multiplication.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return Result of @ref lighter::mul(double,const lighter::Tensor&).
     */
    inline Tensor operator*(Scalar lhs, const Tensor& rhs)
    {
        return mul(lhs, rhs);
    }

    /**
     * @brief Divides each element of the left operand by the right.
     * @param lhs Numerator tensor.
     * @param rhs Denominator tensor.
     * @return A newly allocated tensor containing the element-wise quotient.
     * @throws std::invalid_argument If the operands are on different devices,
     *         or their shapes cannot be broadcast together.
     *
     * The operands use the same broadcasting rules as
     * @ref lighter::add(const lighter::Tensor&,const lighter::Tensor&). Mixed
     * dtypes are promoted via @ref dtype::promote_types, and non-floating
     * results are promoted to `FLOAT32` for true floating-point division.
     */
    Tensor div(const Tensor& lhs, const Tensor& rhs);

    /**
     * @brief Divides each element of a tensor by a scalar value.
     * @param lhs Numerator tensor.
     * @param rhs Scalar denominator converted to @p lhs's dtype.
     * @return A newly allocated tensor with @p lhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p rhs cannot be represented in @p
     *         lhs's integer dtype.
     *
     * For integer dtypes, division follows C++ integer division semantics and
     * truncates toward zero.
     */
    Tensor div(const Tensor& lhs, Scalar rhs);

    /**
     * @brief Divides a scalar value by each element of a tensor.
     * @param lhs Scalar numerator converted to @p rhs's dtype.
     * @param rhs Denominator tensor.
     * @return A newly allocated tensor with @p rhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p lhs cannot be represented in @p
     *         rhs's integer dtype.
     *
     * For integer dtypes, division follows C++ integer division semantics and
     * truncates toward zero.
     */
    Tensor div(Scalar lhs, const Tensor& rhs);

    /**
     * @brief Element-wise tensor division.
     * @param lhs Numerator tensor.
     * @param rhs Denominator tensor.
     * @return Result of @ref lighter::div(const lighter::Tensor&,const
     * lighter::Tensor&).
     */
    inline Tensor operator/(const Tensor& lhs, const Tensor& rhs)
    {
        return div(lhs, rhs);
    }

    /**
     * @brief Tensor-scalar division.
     * @param lhs Numerator tensor.
     * @param rhs Scalar denominator converted to @p lhs's dtype.
     * @return Result of @ref lighter::div(const lighter::Tensor&,double).
     */
    inline Tensor operator/(const Tensor& lhs, Scalar rhs)
    {
        return div(lhs, rhs);
    }

    /**
     * @brief Scalar-tensor division.
     * @param lhs Scalar numerator converted to @p rhs's dtype.
     * @param rhs Denominator tensor.
     * @return Result of @ref lighter::div(double,const lighter::Tensor&).
     */
    inline Tensor operator/(Scalar lhs, const Tensor& rhs)
    {
        return div(lhs, rhs);
    }

    /**
     * @brief Raises each element of the base tensor to the corresponding
     *        element of the exponent tensor.
     * @param lhs Base tensor.
     * @param rhs Exponent tensor.
     * @return A newly allocated tensor containing the element-wise power.
     * @throws std::invalid_argument If the operands are on different devices,
     *         or their shapes cannot be broadcast together.
     *
     * The operands use the same broadcasting rules as
     * @ref lighter::add(const lighter::Tensor&,const lighter::Tensor&). Mixed
     * dtypes are promoted via @ref dtype::promote_types.
     *
     * Floating-point dtypes evaluate `std::pow(lhs, rhs)`. Non-floating dtypes
     * are converted to `double`, evaluated with `std::pow`, and cast back to
     * the operands' dtype.
     */
    Tensor pow(const Tensor& lhs, const Tensor& rhs);

    /**
     * @brief Raises each element of a tensor to a scalar exponent.
     * @param lhs Base tensor.
     * @param rhs Scalar exponent converted to @p lhs's dtype.
     * @return A newly allocated tensor with @p lhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p rhs cannot be represented in @p
     *         lhs's integer dtype.
     *
     * Floating-point dtypes evaluate `std::pow(lhs, rhs)`. Non-floating dtypes
     * are converted to `double`, evaluated with `std::pow`, and cast back to
     * @p lhs's dtype.
     */
    Tensor pow(const Tensor& lhs, Scalar rhs);

    /**
     * @brief Raises a scalar base to each element of an exponent tensor.
     * @param lhs Scalar base converted to @p rhs's dtype.
     * @param rhs Exponent tensor.
     * @return A newly allocated tensor with @p rhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p lhs cannot be represented in @p
     *         rhs's integer dtype.
     *
     * Floating-point dtypes evaluate `std::pow(lhs, rhs)`. Non-floating dtypes
     * are converted to `double`, evaluated with `std::pow`, and cast back to
     * @p rhs's dtype.
     */
    Tensor pow(Scalar lhs, const Tensor& rhs);

    /**
     * @brief Computes the element-wise maximum of two tensors.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated tensor with the broadcasted shape, the
     *         promoted dtype (@ref dtype::promote_types), and the operands'
     *         device.
     * @throws std::invalid_argument If the operands are on different devices,
     *         or their shapes cannot be broadcast together.
     *
     * Uses the same broadcasting rules as
     * @ref lighter::add(const lighter::Tensor&,const lighter::Tensor&).
     * Propagates `NaN` for floating-point operands. On backward, gradients are
     * routed to the larger operand and split evenly (`0.5`/`0.5`) on ties.
     */
    Tensor max(const Tensor& lhs, const Tensor& rhs);

    /**
     * @brief Computes the element-wise maximum of a tensor and a scalar value.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return A newly allocated tensor with @p lhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p rhs cannot be represented in @p
     *         lhs's integer dtype.
     *
     * Propagates `NaN` for floating-point operands.
     */
    Tensor max(const Tensor& lhs, Scalar rhs);

    /** @brief Exact floating-point overload avoiding `double -> ptrdiff_t`
     *         ambiguity with `reductions.hpp`'s `max(Tensor, dim)`. */
    template <std::floating_point T> inline Tensor max(const Tensor& lhs, T rhs)
    {
        return max(lhs, Scalar(rhs));
    }

    /**
     * @brief Computes the element-wise maximum of a scalar value and a tensor.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return A newly allocated tensor with @p rhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p lhs cannot be represented in @p
     *         rhs's integer dtype.
     *
     * Propagates `NaN` for floating-point operands.
     */
    Tensor max(Scalar lhs, const Tensor& rhs);

    /**
     * @brief Computes the element-wise minimum of two tensors.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return A newly allocated tensor with the broadcasted shape, the
     *         promoted dtype (@ref dtype::promote_types), and the operands'
     *         device.
     * @throws std::invalid_argument If the operands are on different devices,
     *         or their shapes cannot be broadcast together.
     *
     * Uses the same broadcasting rules as
     * @ref lighter::add(const lighter::Tensor&,const lighter::Tensor&).
     * Propagates `NaN` for floating-point operands. On backward, gradients are
     * routed to the smaller operand and split evenly (`0.5`/`0.5`) on ties.
     */
    Tensor min(const Tensor& lhs, const Tensor& rhs);

    /**
     * @brief Computes the element-wise minimum of a tensor and a scalar value.
     * @param lhs Left tensor operand.
     * @param rhs Scalar value converted to @p lhs's dtype.
     * @return A newly allocated tensor with @p lhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p rhs cannot be represented in @p
     *         lhs's integer dtype.
     *
     * Propagates `NaN` for floating-point operands.
     */
    Tensor min(const Tensor& lhs, Scalar rhs);

    /** @brief Exact floating-point overload avoiding `double -> ptrdiff_t`
     *         ambiguity with `reductions.hpp`'s `min(Tensor, dim)`. */
    template <std::floating_point T> inline Tensor min(const Tensor& lhs, T rhs)
    {
        return min(lhs, Scalar(rhs));
    }

    /**
     * @brief Computes the element-wise minimum of a scalar value and a tensor.
     * @param lhs Scalar value converted to @p rhs's dtype.
     * @param rhs Right tensor operand.
     * @return A newly allocated tensor with @p rhs's shape, dtype, and device.
     * @throws std::invalid_argument If @p lhs cannot be represented in @p
     *         rhs's integer dtype.
     *
     * Propagates `NaN` for floating-point operands.
     */
    Tensor min(Scalar lhs, const Tensor& rhs);
} // namespace lighter
