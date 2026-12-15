#pragma once

#include <lighter/core/tensor.hpp>
#include <stdexcept>

namespace lighter::cuda
{
    Tensor add(const Tensor& lhs, const Tensor& rhs)
    {
        (void)lhs;
        (void)rhs;
        throw std::logic_error("Not implemented yet.");
    }
    Tensor sub(const Tensor& lhs, const Tensor& rhs)
    {
        (void)lhs;
        (void)rhs;
        throw std::logic_error("Not implemented yet.");
    }
    Tensor mul(const Tensor& lhs, const Tensor& rhs)
    {
        (void)lhs;
        (void)rhs;
        throw std::logic_error("Not implemented yet.");
    }
    Tensor div(const Tensor& lhs, const Tensor& rhs)
    {
        (void)lhs;
        (void)rhs;
        throw std::logic_error("Not implemented yet.");
    }
} // namespace lighter::cuda
