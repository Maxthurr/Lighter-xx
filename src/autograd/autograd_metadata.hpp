#pragma once

#include <lighter/core/tensor.hpp>
#include <memory>
#include <optional>

namespace lighter::autograd::detail
{
    class AutogradNode;

    struct AutogradMeta
    {
        bool requires_grad = false;
        std::shared_ptr<AutogradNode> grad_fn;
        std::optional<Tensor> grad;
    };
} // namespace lighter::autograd::detail
