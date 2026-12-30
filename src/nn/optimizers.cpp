#include "autograd/autograd_tensor_access.hpp"

#include <cmath>
#include <cstddef>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/optimizers.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace lighter::nn
{
    namespace
    {
        void validate_adam_params(double lr, double beta1, double beta2,
                                  double eps, double weight_decay,
                                  const char* name)
        {
            if (lr < 0.0)
                throw std::invalid_argument(std::string(name) +
                                            ": lr must be non-negative");
            if (beta1 < 0.0 || beta1 >= 1.0)
                throw std::invalid_argument(std::string(name) +
                                            ": beta1 must be in [0, 1)");
            if (beta2 < 0.0 || beta2 >= 1.0)
                throw std::invalid_argument(std::string(name) +
                                            ": beta2 must be in [0, 1)");
            if (eps <= 0.0)
                throw std::invalid_argument(std::string(name) +
                                            ": eps must be positive");
            if (weight_decay < 0.0)
                throw std::invalid_argument(
                    std::string(name) + ": weight_decay must be non-negative");
        }

        void adam_update_param(Tensor& param, const Tensor& g,
                               std::optional<Tensor>& m,
                               std::optional<Tensor>& v, double beta1,
                               double beta2, double eps, double step_size,
                               double inv_sqrt_bc2)
        {
            if (!m.has_value())
            {
                m = Tensor::zeros_like(param);
                v = Tensor::zeros_like(param);
            }

            *m *= beta1;
            *m += (1.0 - beta1) * g;

            *v *= beta2;
            *v += (1.0 - beta2) * (g * g);

            const Tensor denom = v->sqrt() * inv_sqrt_bc2 + eps;
            param -= step_size * (*m / denom);
        }
    } // namespace

    void Optimizer::zero_grad()
    {
        for (const auto& param : params_)
            autograd::detail::AutogradTensorAccess::clear_grad(*param);
    }

    SGD::SGD(std::vector<std::shared_ptr<Tensor>> params, double lr,
             double momentum, double weight_decay)
        : Optimizer(std::move(params))
        , lr_(lr)
        , momentum_(momentum)
        , weight_decay_(weight_decay)
        , velocities_(momentum != 0.0 ? params_.size() : 0)
    {
        if (lr_ < 0.0)
            throw std::invalid_argument("SGD: lr must be non-negative");
        if (momentum_ < 0.0)
            throw std::invalid_argument("SGD: momentum must be non-negative");
        if (weight_decay_ < 0.0)
            throw std::invalid_argument(
                "SGD: weight_decay must be non-negative");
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

    Adam::Adam(std::vector<std::shared_ptr<Tensor>> params, double lr,
               double beta1, double beta2, double eps, double weight_decay)
        : Optimizer(std::move(params))
        , lr_(lr)
        , beta1_(beta1)
        , beta2_(beta2)
        , eps_(eps)
        , weight_decay_(weight_decay)
        , m_(params_.size())
        , v_(params_.size())
    {
        validate_adam_params(lr_, beta1_, beta2_, eps_, weight_decay_, "Adam");
    }

    void Adam::step()
    {
        NoGrad guard;

        ++step_count_;
        const double t = static_cast<double>(step_count_);
        const double step_size = lr_ / (1.0 - std::pow(beta1_, t));
        const double inv_sqrt_bc2 = 1.0 / std::sqrt(1.0 - std::pow(beta2_, t));

        for (std::size_t i = 0; i < params_.size(); ++i)
        {
            Tensor& param = *params_[i];
            const auto grad_opt = param.grad();
            if (!grad_opt.has_value())
                continue;

            Tensor d_p = *grad_opt;
            if (weight_decay_ != 0.0)
                d_p = d_p + weight_decay_ * param;

            adam_update_param(param, d_p, m_[i], v_[i], beta1_, beta2_, eps_,
                              step_size, inv_sqrt_bc2);
        }
    }

    AdamW::AdamW(std::vector<std::shared_ptr<Tensor>> params, double lr,
                 double beta1, double beta2, double eps, double weight_decay)
        : Optimizer(std::move(params))
        , lr_(lr)
        , beta1_(beta1)
        , beta2_(beta2)
        , eps_(eps)
        , weight_decay_(weight_decay)
        , m_(params_.size())
        , v_(params_.size())
    {
        validate_adam_params(lr_, beta1_, beta2_, eps_, weight_decay_, "AdamW");
    }

    void AdamW::step()
    {
        NoGrad guard;

        ++step_count_;
        const double t = static_cast<double>(step_count_);
        const double step_size = lr_ / (1.0 - std::pow(beta1_, t));
        const double inv_sqrt_bc2 = 1.0 / std::sqrt(1.0 - std::pow(beta2_, t));
        const double decay_factor = 1.0 - lr_ * weight_decay_;

        for (std::size_t i = 0; i < params_.size(); ++i)
        {
            Tensor& param = *params_[i];
            const auto grad_opt = param.grad();
            if (!grad_opt.has_value())
                continue;

            if (weight_decay_ != 0.0)
                param *= decay_factor;

            adam_update_param(param, *grad_opt, m_[i], v_[i], beta1_, beta2_,
                              eps_, step_size, inv_sqrt_bc2);
        }
    }
} // namespace lighter::nn
