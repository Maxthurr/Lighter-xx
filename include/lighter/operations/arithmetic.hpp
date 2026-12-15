#pragma once

#include <lighter/core/tensor.hpp>

namespace lighter
{
    Tensor add(const Tensor& lhs, const Tensor& rhs);
    inline Tensor operator+(const Tensor& lhs, const Tensor& rhs)
    {
        return add(lhs, rhs);
    }

    Tensor sub(const Tensor& lhs, const Tensor& rhs);
    inline Tensor operator-(const Tensor& lhs, const Tensor& rhs)
    {
        return sub(lhs, rhs);
    }

    Tensor mul(const Tensor& lhs, const Tensor& rhs);
    inline Tensor operator*(const Tensor& lhs, const Tensor& rhs)
    {
        return mul(lhs, rhs);
    }

    Tensor div(const Tensor& lhs, const Tensor& rhs);
    inline Tensor operator/(const Tensor& lhs, const Tensor& rhs)
    {
        return div(lhs, rhs);
    }
} // namespace lighter
