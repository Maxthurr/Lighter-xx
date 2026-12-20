#pragma once

#include "autograd/autograd_node.hpp"

#include <lighter/core/tensor.hpp>
#include <memory>

namespace lighter::autograd::detail
{
    void backward(std::shared_ptr<AutogradNode> root,
                  const Tensor& initial_gradient);
} // namespace lighter::autograd::detail
