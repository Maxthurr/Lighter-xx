#pragma once

#include <lighter/core/tensor.hpp>

namespace lighter::detail
{
    template <typename Op>
    void unary_elementwise_into(const Tensor& input, Tensor& result, Op op);

    template <typename Op> Tensor unary_elementwise(const Tensor& input, Op op);
} // namespace lighter::detail

#include "operations/detail/unary_elementwise.hxx"
