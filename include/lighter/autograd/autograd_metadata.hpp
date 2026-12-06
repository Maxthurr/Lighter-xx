#pragma once

#include <lighter/core/tensor.hpp>
#include <memory>
#include <optional>

namespace lighter
{
    class AutogradNode; // TODO Define this class

    namespace autograd::detail
    {
        struct AutogradMeta
        {
            bool requires_grad = false;
            std::shared_ptr<AutogradNode> grad_fn;
            std::optional<Tensor> grad;
        };

    } // namespace autograd::detail
} // namespace lighter
