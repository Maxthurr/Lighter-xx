/**
 * @file unary_functors.hpp
 * @brief Host/device functors for unary elementwise operations.
 */

#pragma once

#include <cmath>
#include <lighter/macros.hpp>
#include <type_traits>

namespace lighter::ops::detail
{
    // --- Elementary ---

    /** @brief Functor for negation; returns `!x` for `bool` and wraps for
     *         unsigned types (`0 - x`). */
    struct Neg
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_same_v<T, bool>)
                return !x;
            else if constexpr (std::is_unsigned_v<T>)
                return static_cast<T>(0 - x);
            else
                return static_cast<T>(-x);
        }
    };

    /** @brief Functor for absolute value; returns `x` unchanged for `bool` and
     *         unsigned types. */
    struct Abs
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::abs(x);
            else if constexpr (std::is_same_v<T, bool> ||
                               std::is_unsigned_v<T>)
                return x;
            else
                return x < static_cast<T>(0) ? static_cast<T>(-x) : x;
        }
    };

    /** @brief Functor for sign (`-1`, `0`, `1`); preserves `+0`, `-0`, and `NaN`
     *         for floating-point inputs, and returns `x` for `bool`. */
    struct Sign
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_same_v<T, bool>)
                return x;
            else if constexpr (std::is_unsigned_v<T>)
                return static_cast<T>(x > static_cast<T>(0));
            else if constexpr (std::is_floating_point_v<T>)
            {
                if (x > static_cast<T>(0))
                    return static_cast<T>(1);
                if (x < static_cast<T>(0))
                    return static_cast<T>(-1);
                return x;
            }
            else
                return static_cast<T>((x > static_cast<T>(0)) -
                                      (x < static_cast<T>(0)));
        }
    };

    // --- Rounding ---

    /** @brief Functor for floor; no-op for integral and `bool` types. */
    struct Floor
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::floor(x);
            else
                return x;
        }
    };

    /** @brief Functor for ceiling; no-op for integral and `bool` types. */
    struct Ceil
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::ceil(x);
            else
                return x;
        }
    };

    /** @brief Functor for rounding to nearest integer (half away from zero);
     *         no-op for integral and `bool` types. */
    struct Round
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::round(x);
            else
                return x;
        }
    };

    /** @brief Functor for truncation toward zero; no-op for integral and `bool`
     *         types. */
    struct Trunc
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::trunc(x);
            else
                return x;
        }
    };

    // --- Exponential, logarithmic, and root ---

    /** @brief Functor for natural logarithm; evaluates via `double` and casts
     *         back for non-floating types. */
    struct Log
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::log(x);
            else
                return static_cast<T>(std::log(static_cast<double>(x)));
        }
    };

    /** @brief Functor for exponential (`e^x`); evaluates via `double` and casts
     *         back for non-floating types. */
    struct Exp
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::exp(x);
            else
                return static_cast<T>(std::exp(static_cast<double>(x)));
        }
    };

    /** @brief Functor for square root; evaluates via `double` and casts back
     *         for non-floating types. */
    struct Sqrt
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::sqrt(x);
            else
                return static_cast<T>(std::sqrt(static_cast<double>(x)));
        }
    };

    // --- Trigonometric and hyperbolic ---

    /** @brief Functor for sine; evaluates via `double` and casts back for
     *         non-floating types. */
    struct Sin
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::sin(x);
            else
                return static_cast<T>(std::sin(static_cast<double>(x)));
        }
    };

    /** @brief Functor for cosine; evaluates via `double` and casts back for
     *         non-floating types. */
    struct Cos
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::cos(x);
            else
                return static_cast<T>(std::cos(static_cast<double>(x)));
        }
    };

    /** @brief Functor for hyperbolic tangent; evaluates via `double` and casts
     *         back for non-floating types. */
    struct Tanh
    {
        template <typename T> LIGHTER_HOST_DEVICE T operator()(const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::tanh(x);
            else
                return static_cast<T>(std::tanh(static_cast<double>(x)));
        }
    };
} // namespace lighter::ops::detail
