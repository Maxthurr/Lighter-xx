#pragma once

#include "operations/utils.hpp"

#include <lighter/core/tensor.hpp>

namespace lighter::detail
{
    template <typename Op, bool FloatOnly>
    void unary_elementwise_into(const Tensor& input, Tensor& result, Op op);

    template <typename Op, bool FloatOnly = false>
    Tensor unary_elementwise(const Tensor& input, Op op);

    template <typename Op, bool PromoteToFloat = false, typename MakeNode>
    Tensor unary_op(const Tensor& input, Op op, MakeNode&& make_node)
    {
        auto run = [&](const Tensor& x) {
            Tensor result = unary_elementwise<Op, PromoteToFloat>(x, op);
            ops::detail::attach_unary_grad_fn(result, x, [&] {
                return make_node(x, result);
            });
            return result;
        };
        if constexpr (PromoteToFloat)
            return ops::detail::with_float_input(input, run);
        return run(input);
    }
} // namespace lighter::detail

#include "operations/detail/unary_elementwise.hxx"
