#pragma once

#include <cmath>
#include <lighter/macros.hpp>
#include <type_traits>

#define LIGHTER_MAKE_BINARY_FUNCTOR(name, op)                                  \
    struct name                                                                \
    {                                                                          \
        template <typename T>                                                  \
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs) const       \
        {                                                                      \
            return lhs op rhs;                                                 \
        }                                                                      \
    }

namespace lighter::ops::detail
{
    LIGHTER_MAKE_BINARY_FUNCTOR(Add, +);
    LIGHTER_MAKE_BINARY_FUNCTOR(Sub, -);
    struct Mul
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs) const
        {
            if constexpr (std::is_same_v<T, bool>)
                return lhs && rhs;
            else
                return lhs * rhs;
        }
    };
    LIGHTER_MAKE_BINARY_FUNCTOR(Div, /);

    struct Pow
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs) const
        {
            if constexpr (std::is_floating_point_v<T>)
                return std::pow(lhs, rhs);
            else
                return static_cast<T>(std::pow(static_cast<double>(lhs),
                                               static_cast<double>(rhs)));
        }
    };

    /** @brief Functor for element-wise maximum; propagates `NaN`. */
    struct Max
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs) const
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(lhs))
                    return lhs;
                if (std::isnan(rhs))
                    return rhs;
            }
            return lhs >= rhs ? lhs : rhs;
        }
    };

    /** @brief Functor for element-wise minimum; propagates `NaN`. */
    struct Min
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs) const
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(lhs))
                    return lhs;
                if (std::isnan(rhs))
                    return rhs;
            }
            return lhs <= rhs ? lhs : rhs;
        }
    };

    /** @brief Gradient weight for the first operand of `max(lhs, rhs)`
     *         (`1` if `lhs > rhs`, `0` if `lhs < rhs`, `0.5` on ties). */
    struct MaxGradMask
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs) const
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(lhs))
                    return std::isnan(rhs) ? static_cast<T>(0.5) :
                                             static_cast<T>(1);
                if (std::isnan(rhs))
                    return static_cast<T>(0);
                if (lhs == rhs)
                    return static_cast<T>(0.5);
                return lhs > rhs ? static_cast<T>(1) : static_cast<T>(0);
            }
            else
            {
                return lhs >= rhs ? static_cast<T>(1) : static_cast<T>(0);
            }
        }
    };

    /** @brief Gradient weight for the first operand of `min(lhs, rhs)`
     *         (`1` if `lhs < rhs`, `0` if `lhs > rhs`, `0.5` on ties). */
    struct MinGradMask
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs) const
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(lhs))
                    return std::isnan(rhs) ? static_cast<T>(0.5) :
                                             static_cast<T>(1);
                if (std::isnan(rhs))
                    return static_cast<T>(0);
                if (lhs == rhs)
                    return static_cast<T>(0.5);
                return lhs < rhs ? static_cast<T>(1) : static_cast<T>(0);
            }
            else
            {
                return lhs <= rhs ? static_cast<T>(1) : static_cast<T>(0);
            }
        }
    };

    /** @brief Mask returning `1` where `lhs == rhs` (including `NaN == NaN`)
     *         and `0` otherwise. */
    struct EqualMask
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs) const
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(lhs) && std::isnan(rhs))
                    return static_cast<T>(1);
            }
            return lhs == rhs ? static_cast<T>(1) : static_cast<T>(0);
        }
    };

    LIGHTER_MAKE_BINARY_FUNCTOR(Eq, ==);
    LIGHTER_MAKE_BINARY_FUNCTOR(Ne, !=);
    LIGHTER_MAKE_BINARY_FUNCTOR(Lt, <);
    LIGHTER_MAKE_BINARY_FUNCTOR(Le, <=);
    LIGHTER_MAKE_BINARY_FUNCTOR(Gt, >);
    LIGHTER_MAKE_BINARY_FUNCTOR(Ge, >=);
} // namespace lighter::ops::detail
