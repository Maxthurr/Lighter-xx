#include "autograd/autograd_tensor_access.hpp"
#include "memory/fill_memory.hpp"

#include <cmath>
#include <cstddef>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/nn/init.hpp>
#include <lighter/operations/random.hpp>
#include <stdexcept>

namespace lighter::nn::init
{
    namespace
    {
        std::size_t select_fan(const Tensor& tensor, FanMode mode)
        {
            const Fan fan = calculate_fan_in_and_fan_out(tensor);
            std::size_t selected = 0;
            switch (mode)
            {
            case FanMode::FAN_IN:
                selected = fan.in;
                break;
            case FanMode::FAN_OUT:
                selected = fan.out;
                break;
            default:
                throw std::invalid_argument("nn::init: invalid FanMode");
            }

            if (selected == 0)
                throw std::invalid_argument(
                    "nn::init: fan size must be non-zero for initialization");
            return selected;
        }
    } // namespace

    Fan calculate_fan_in_and_fan_out(const Tensor& tensor)
    {
        const auto& shape = tensor.shape();
        if (shape.size() < 2)
            throw std::invalid_argument(
                "nn::init::calculate_fan: fan in and fan out cannot be "
                "computed for tensor with fewer than 2 dimensions");

        const std::size_t num_output_fmaps = shape[0];
        const std::size_t num_input_fmaps = shape[1];
        std::size_t receptive_field_size = 1;
        for (std::size_t i = 2; i < shape.size(); ++i)
            receptive_field_size *= shape[i];

        return {num_input_fmaps * receptive_field_size,
                num_output_fmaps * receptive_field_size};
    }

    double calculate_gain(Nonlinearity nonlinearity, double param)
    {
        switch (nonlinearity)
        {
        case Nonlinearity::LINEAR:
        case Nonlinearity::SIGMOID:
            return 1.0;
        case Nonlinearity::TANH:
            return 5.0 / 3.0;
        case Nonlinearity::RELU:
            return std::sqrt(2.0);
        case Nonlinearity::LEAKY_RELU:
            return std::sqrt(2.0 / (1.0 + param * param));
        default:
            throw std::invalid_argument(
                "nn::init::calculate_gain: invalid Nonlinearity");
        }
    }

    Tensor& constant_(Tensor& tensor, double value)
    {
        if (!tensor.is_contiguous())
            throw std::logic_error(
                "nn::init::constant_: requires a contiguous tensor");

        NoGrad guard;
        if (tensor.size() > 0)
        {
            dtype::dispatch(tensor.dtype(), [&]<typename T>() {
                const T converted = static_cast<T>(value);
                memory::fill_memory(tensor.data(), tensor.dtype(), &converted,
                                    tensor.device(), tensor.size());
            });
        }
        autograd::detail::AutogradTensorAccess::bump_version(tensor);
        return tensor;
    }

    Tensor& zeros_(Tensor& tensor)
    {
        return constant_(tensor, 0.0);
    }

    Tensor& ones_(Tensor& tensor)
    {
        return constant_(tensor, 1.0);
    }

    Tensor& uniform_(Tensor& tensor, double low, double high)
    {
        NoGrad guard;
        return lighter::uniform_(tensor, low, high);
    }

    Tensor& normal_(Tensor& tensor, double mean, double std)
    {
        NoGrad guard;
        return lighter::normal_(tensor, mean, std);
    }

    Tensor& xavier_uniform_(Tensor& tensor, double gain)
    {
        const Fan fan = calculate_fan_in_and_fan_out(tensor);
        const std::size_t fan_sum = fan.in + fan.out;
        if (fan_sum == 0)
            throw std::invalid_argument(
                "nn::init::xavier_uniform_: fan_in + fan_out must be non-zero");

        const double bound =
            gain * std::sqrt(6.0 / static_cast<double>(fan_sum));
        return init::uniform_(tensor, -bound, bound);
    }

    Tensor& xavier_normal_(Tensor& tensor, double gain)
    {
        const Fan fan = calculate_fan_in_and_fan_out(tensor);
        const std::size_t fan_sum = fan.in + fan.out;
        if (fan_sum == 0)
            throw std::invalid_argument(
                "nn::init::xavier_normal_: fan_in + fan_out must be non-zero");

        const double std = gain * std::sqrt(2.0 / static_cast<double>(fan_sum));
        return init::normal_(tensor, 0.0, std);
    }

    Tensor& kaiming_uniform_(Tensor& tensor, double a, FanMode mode,
                             Nonlinearity nonlinearity)
    {
        const std::size_t fan = select_fan(tensor, mode);
        const double gain = calculate_gain(nonlinearity, a);
        const double std = gain / std::sqrt(static_cast<double>(fan));
        const double bound = std::sqrt(3.0) * std;
        return init::uniform_(tensor, -bound, bound);
    }

    Tensor& kaiming_normal_(Tensor& tensor, double a, FanMode mode,
                            Nonlinearity nonlinearity)
    {
        const std::size_t fan = select_fan(tensor, mode);
        const double gain = calculate_gain(nonlinearity, a);
        const double std = gain / std::sqrt(static_cast<double>(fan));
        return init::normal_(tensor, 0.0, std);
    }
} // namespace lighter::nn::init
