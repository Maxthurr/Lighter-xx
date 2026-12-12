#pragma once

#include "autograd/autograd_node.hpp"

#include <lighter/core/tensor.hpp>
#include <memory>
#include <optional>

namespace lighter::autograd::detail
{
    class AccumulateGrad;

    struct AutogradMeta
    {
        explicit AutogradMeta(bool requires_grad = false)
            : requires_grad(requires_grad)
        {}

        bool requires_grad;
        bool is_leaf = true;
        std::shared_ptr<AutogradNode> grad_fn;
        std::weak_ptr<AccumulateGrad> grad_accumulator;
        std::optional<Tensor> grad;
    };

    struct AutogradState
    {
        std::shared_ptr<AutogradMeta> meta;
    };
} // namespace lighter::autograd::detail
