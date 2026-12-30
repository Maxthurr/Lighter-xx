#include "accumulate_grad.hpp"

#include "autograd_metadata.hpp"
#include "autograd_node.hpp"
#include "autograd_tensor_access.hpp"

#include <format>
#include <lighter/core/tensor.hpp>
#include <stdexcept>

namespace lighter::autograd::detail
{
    Gradients AccumulateGrad::backward(const Gradients& grad_outputs)
    {
        if (grad_outputs.size() != 1)
            throw std::invalid_argument(std::format(
                "AccumulateGrad::apply: expected 1 element for grad_outputs "
                "but got {}",
                grad_outputs.size()));

        auto& meta = state_->meta;
        if (!meta)
            throw std::logic_error(
                "AccumulateGrad::apply: tensor metadata should not be null");

        if (!meta->requires_grad)
            return {};

        const auto& grad = grad_outputs[0];
        if (!grad.has_value())
            return {};

        AutogradTensorAccess::accumulate_gradient(meta->grad, *grad);

        return {};
    }
} // namespace lighter::autograd::detail
