#pragma once

#include "autograd_node.hpp"

#include <lighter/core/tensor.hpp>

namespace lighter::autograd::detail
{
    void backward(const Gradients& grad_outputs);
} // namespace lighter::autograd::detail
