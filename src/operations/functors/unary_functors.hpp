#pragma once

#include <lighter/macros.hpp>
#include <type_traits>

namespace lighter::ops::detail
{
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
} // namespace lighter::ops::detail
