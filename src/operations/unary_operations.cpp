#include "autograd/nodes/unary.hpp"
#include "operations/detail/unary_elementwise.hpp"
#include "operations/functors/unary_functors.hpp"
#include "operations/utils.hpp"

#include <lighter/operations/arithmetic.hpp>
#include <memory>

namespace lighter
{
    using ops::detail::attach_unary_grad_fn;
    using ops::detail::with_float_input;

    // --- Elementary ---

    Tensor pos(const Tensor& input)
    {
        return input;
    }

    Tensor neg(const Tensor& input)
    {
        Tensor result = detail::unary_elementwise(input, ops::detail::Neg{});
        attach_unary_grad_fn(result, input, [] {
            return std::make_shared<autograd::detail::NegBackward>();
        });
        return result;
    }

    Tensor abs(const Tensor& input)
    {
        Tensor result = detail::unary_elementwise(input, ops::detail::Abs{});
        attach_unary_grad_fn(result, input, [&input] {
            return std::make_shared<autograd::detail::AbsBackward>(input);
        });
        return result;
    }

    Tensor sign(const Tensor& input)
    {
        Tensor result = detail::unary_elementwise(input, ops::detail::Sign{});
        attach_unary_grad_fn(result, input, [] {
            return std::make_shared<autograd::detail::SignBackward>();
        });
        return result;
    }

    // --- Rounding ---

    Tensor floor(const Tensor& input)
    {
        Tensor result = detail::unary_elementwise(input, ops::detail::Floor{});
        attach_unary_grad_fn(result, input, [] {
            return std::make_shared<autograd::detail::FloorBackward>();
        });
        return result;
    }

    Tensor ceil(const Tensor& input)
    {
        Tensor result = detail::unary_elementwise(input, ops::detail::Ceil{});
        attach_unary_grad_fn(result, input, [] {
            return std::make_shared<autograd::detail::CeilBackward>();
        });
        return result;
    }

    Tensor round(const Tensor& input)
    {
        Tensor result = detail::unary_elementwise(input, ops::detail::Round{});
        attach_unary_grad_fn(result, input, [] {
            return std::make_shared<autograd::detail::RoundBackward>();
        });
        return result;
    }

    Tensor trunc(const Tensor& input)
    {
        Tensor result = detail::unary_elementwise(input, ops::detail::Trunc{});
        attach_unary_grad_fn(result, input, [] {
            return std::make_shared<autograd::detail::TruncBackward>();
        });
        return result;
    }

    // --- Exponential, logarithmic, and root ---

    Tensor log(const Tensor& input)
    {
        return with_float_input(input, [](const Tensor& promoted) {
            Tensor result =
                detail::unary_elementwise(promoted, ops::detail::Log{});
            attach_unary_grad_fn(result, promoted, [&promoted] {
                return std::make_shared<autograd::detail::LogBackward>(
                    promoted);
            });
            return result;
        });
    }

    Tensor exp(const Tensor& input)
    {
        return with_float_input(input, [](const Tensor& promoted) {
            Tensor result =
                detail::unary_elementwise(promoted, ops::detail::Exp{});
            attach_unary_grad_fn(result, promoted, [&result] {
                return std::make_shared<autograd::detail::ExpBackward>(result);
            });
            return result;
        });
    }

    Tensor sqrt(const Tensor& input)
    {
        return with_float_input(input, [](const Tensor& promoted) {
            Tensor result =
                detail::unary_elementwise(promoted, ops::detail::Sqrt{});
            attach_unary_grad_fn(result, promoted, [&result] {
                return std::make_shared<autograd::detail::SqrtBackward>(result);
            });
            return result;
        });
    }

    // --- Trigonometric and hyperbolic ---

    Tensor sin(const Tensor& input)
    {
        return with_float_input(input, [](const Tensor& promoted) {
            Tensor result =
                detail::unary_elementwise(promoted, ops::detail::Sin{});
            attach_unary_grad_fn(result, promoted, [&promoted] {
                return std::make_shared<autograd::detail::SinBackward>(
                    promoted);
            });
            return result;
        });
    }

    Tensor cos(const Tensor& input)
    {
        return with_float_input(input, [](const Tensor& promoted) {
            Tensor result =
                detail::unary_elementwise(promoted, ops::detail::Cos{});
            attach_unary_grad_fn(result, promoted, [&promoted] {
                return std::make_shared<autograd::detail::CosBackward>(
                    promoted);
            });
            return result;
        });
    }

    Tensor tanh(const Tensor& input)
    {
        return with_float_input(input, [](const Tensor& promoted) {
            Tensor result =
                detail::unary_elementwise(promoted, ops::detail::Tanh{});
            attach_unary_grad_fn(result, promoted, [&result] {
                return std::make_shared<autograd::detail::TanhBackward>(result);
            });
            return result;
        });
    }

    // --- Tensor member wrappers ---

    Tensor Tensor::abs() const
    {
        return lighter::abs(*this);
    }

    Tensor Tensor::sign() const
    {
        return lighter::sign(*this);
    }

    Tensor Tensor::floor() const
    {
        return lighter::floor(*this);
    }

    Tensor Tensor::ceil() const
    {
        return lighter::ceil(*this);
    }

    Tensor Tensor::round() const
    {
        return lighter::round(*this);
    }

    Tensor Tensor::trunc() const
    {
        return lighter::trunc(*this);
    }

    Tensor Tensor::log() const
    {
        return lighter::log(*this);
    }

    Tensor Tensor::exp() const
    {
        return lighter::exp(*this);
    }

    Tensor Tensor::sqrt() const
    {
        return lighter::sqrt(*this);
    }

    Tensor Tensor::sin() const
    {
        return lighter::sin(*this);
    }

    Tensor Tensor::cos() const
    {
        return lighter::cos(*this);
    }

    Tensor Tensor::tanh() const
    {
        return lighter::tanh(*this);
    }
} // namespace lighter
