#include <cmath>
#include <cstddef>
#include <lighter/nn/init.hpp>
#include <lighter/nn/linear.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/linalg.hpp>
#include <stdexcept>

namespace lighter::nn
{
    Linear::Linear(std::size_t in_features, std::size_t out_features, bool bias,
                   DType dtype, Device device)
        : in_features_(in_features)
        , out_features_(out_features)
    {
        if (in_features_ == 0 || out_features_ == 0)
            throw std::invalid_argument(
                "Linear::Linear: in_features and out_features must be "
                "non-zero");

        weight_ =
            register_parameter("weight", Tensor({out_features_, in_features_},
                                                dtype, device, true));

        if (bias)
            bias_ = register_parameter(
                "bias", Tensor({out_features_}, dtype, device, true));

        reset_parameters();
    }

    void Linear::reset_parameters()
    {
        init::kaiming_uniform_(*weight_, std::sqrt(5.0));
        if (bias_)
        {
            const auto [fan_in, fan_out] =
                init::calculate_fan_in_and_fan_out(*weight_);
            (void)fan_out;
            const double bound = 1.0 / std::sqrt(static_cast<double>(fan_in));
            init::uniform_(*bias_, -bound, bound);
        }
    }

    Tensor Linear::forward(const Tensor& input) const
    {
        Tensor out = lighter::matmul(input, weight_->T());
        if (bias_)
            out = out + *bias_;
        return out;
    }
} // namespace lighter::nn
