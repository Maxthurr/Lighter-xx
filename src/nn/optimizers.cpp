#include "autograd/autograd_tensor_access.hpp"

#include <cstddef>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/optimizers.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <stdexcept>
#include <utility>

namespace lighter::nn
{
    void Optimizer::zero_grad()
    {
        for (const auto& param : params_)
            autograd::detail::AutogradTensorAccess::clear_grad(*param);
    }

    SGD::SGD(std::vector<std::shared_ptr<Tensor>> params, double lr,
             double momentum, double weight_decay)
        : Optimizer(std::move(params)),
          lr_(lr),
          momentum_(momentum),
          weight_decay_(weight_decay),
          velocities_(momentum != 0.0 ? params_.size() : 0)
    {
        if (lr_ < 0.0)
            throw std::invalid_argument("SGD lr must be non-negative");
        if (momentum_ < 0.0)
            throw std::invalid_argument("SGD momentum must be non-negative");
        if (weight_decay_ < 0.0)
            throw std::invalid_argument(
                "SGD weight_decay must be non-negative");
    }

    void SGD::step()
    {
        NoGrad guard;

        for (std::size_t i = 0; i < params_.size(); ++i)
        {
            Tensor& param = *params_[i];
            const auto grad_opt = param.grad();
            if (!grad_opt.has_value())
                continue;

            Tensor d_p = *grad_opt;
            if (weight_decay_ != 0.0)
                d_p = d_p + weight_decay_ * param;

            if (momentum_ != 0.0)
            {
                auto& buf = velocities_[i];
                if (!buf.has_value())
                    buf = d_p.copy();
                else
                {
                    *buf *= momentum_;
                    *buf += d_p;
                }
                d_p = *buf;
            }

            param -= lr_ * d_p;
        }
    }
} // namespace lighter::nn
