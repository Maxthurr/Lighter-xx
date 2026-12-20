#pragma once

#include <lighter/macros.hpp>
#include <type_traits>

#define LIGHTER_MAKE_BINARY_FUNCTOR(name, op)                                  \
    struct name                                                                \
    {                                                                          \
        template <typename T>                                                  \
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs)             \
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
        LIGHTER_HOST_DEVICE T operator()(const T lhs, const T rhs)
        {
            if constexpr (std::is_same_v<T, bool>)
                return lhs && rhs;
            else
                return lhs * rhs;
        }
    };
    LIGHTER_MAKE_BINARY_FUNCTOR(Div, /);
} // namespace lighter::ops::detail
