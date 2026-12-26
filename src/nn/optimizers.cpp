#include "autograd/autograd_tensor_access.hpp"

#include <lighter/core/tensor.hpp>
#include <lighter/nn/optimizers.hpp>

namespace lighter::nn
{
    void Optimizer::zero_grad()
    {
        for (const auto& param : params_)
            autograd::detail::AutogradTensorAccess::clear_grad(*param);
    }
} // namespace lighter::nn
