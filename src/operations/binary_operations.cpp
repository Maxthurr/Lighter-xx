#include "operations/detail/binary_elementwise.hpp"
#include "operations/functors/binary_functors.hpp"

#include <lighter/operations/arithmetic.hpp>

namespace lighter
{
    Tensor add(const Tensor& lhs, const Tensor& rhs)
    {
        return detail::binary_elementwise(lhs, rhs, ops::detail::Add{});
    }

    Tensor sub(const Tensor& lhs, const Tensor& rhs)
    {
        return detail::binary_elementwise(lhs, rhs, ops::detail::Sub{});
    }
    Tensor mul(const Tensor& lhs, const Tensor& rhs)
    {
        return detail::binary_elementwise(lhs, rhs, ops::detail::Mul{});
    }
    Tensor div(const Tensor& lhs, const Tensor& rhs)
    {
        return detail::binary_elementwise(lhs, rhs, ops::detail::Div{});
    }
} // namespace lighter
