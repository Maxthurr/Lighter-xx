/**
 * @file reduction_functors.hpp
 * @brief Host/device functors for tensor reduction operations.
 */

#pragma once

#include <cmath>
#include <lighter/macros.hpp>
#include <limits>
#include <type_traits>

namespace lighter::ops::detail
{
    /** @brief Reduction functor for summation (logical OR for `bool`). */
    struct ReduceSum
    {
        template <typename T>
        static LIGHTER_HOST_DEVICE constexpr T identity() noexcept
        {
            return T{};
        }

        template <typename T>
        LIGHTER_HOST_DEVICE constexpr T operator()(T lhs, T rhs) const noexcept
        {
            if constexpr (std::is_same_v<T, bool>)
                return lhs || rhs;
            else
                return static_cast<T>(lhs + rhs);
        }
    };

    /** @brief Reduction functor for maximum; propagates `NaN` for floats. */
    struct ReduceMax
    {
        template <typename T>
        static LIGHTER_HOST_DEVICE constexpr T identity() noexcept
        {
            if constexpr (std::is_same_v<T, bool>)
                return false;
            else if constexpr (std::is_floating_point_v<T>)
                return static_cast<T>(-INFINITY);
            else
                return std::numeric_limits<T>::lowest();
        }

        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(T lhs, T rhs) const noexcept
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

        template <typename T>
        LIGHTER_HOST_DEVICE bool is_better(T candidate,
                                           T current) const noexcept
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(current))
                    return false;
                if (std::isnan(candidate))
                    return true;
            }
            return candidate > current;
        }
    };

    /** @brief Reduction functor for minimum; propagates `NaN` for floats. */
    struct ReduceMin
    {
        template <typename T>
        static LIGHTER_HOST_DEVICE constexpr T identity() noexcept
        {
            if constexpr (std::is_same_v<T, bool>)
                return true;
            else if constexpr (std::is_floating_point_v<T>)
                return static_cast<T>(INFINITY);
            else
                return std::numeric_limits<T>::max();
        }

        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(T lhs, T rhs) const noexcept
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

        template <typename T>
        LIGHTER_HOST_DEVICE bool is_better(T candidate,
                                           T current) const noexcept
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(current))
                    return false;
                if (std::isnan(candidate))
                    return true;
            }
            return candidate < current;
        }
    };
} // namespace lighter::ops::detail
