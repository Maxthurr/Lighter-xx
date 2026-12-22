#pragma once

#include <cmath>
#include <lighter/macros.hpp>
#include <type_traits>

namespace lighter::ops::detail
{
    // --- Elementary ---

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
                return x; // preserves +0, -0, and NaN
            }
            else
                return static_cast<T>((x > static_cast<T>(0)) -
                                      (x < static_cast<T>(0)));
        }
    };

    // --- Rounding ---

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
