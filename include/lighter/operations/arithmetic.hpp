#pragma once

#include <lighter/core/tensor.hpp>
#include <stdexcept>

namespace lighter
{
    inline Tensor operator+(const Tensor& lhs, const Tensor& rhs)
    {
        (void)lhs;
        (void)rhs;
        throw std::logic_error("Not implemented yet");
    }

    inline Tensor operator-(const Tensor& lhs, const Tensor& rhs)
    {
        (void)lhs;
        (void)rhs;
        throw std::logic_error("Not implemented yet");
    }

    inline Tensor operator*(const Tensor& lhs, const Tensor& rhs)
    {
        (void)lhs;
        (void)rhs;
        throw std::logic_error("Not implemented yet");
    }

    inline Tensor operator/(const Tensor& lhs, const Tensor& rhs)
    {
        (void)lhs;
        (void)rhs;
        throw std::logic_error("Not implemented yet");
    }
} // namespace lighter
