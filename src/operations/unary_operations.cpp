#include "autograd/nodes/unary.hpp"
#include "operations/detail/unary_elementwise.hpp"
#include "operations/functors/unary_functors.hpp"
#include "operations/utils.hpp"

#include <lighter/operations/arithmetic.hpp>
#include <memory>

namespace lighter
{
    using detail::unary_op;

    // --- Elementary ---

    Tensor pos(const Tensor& input)
    {
        return input;
    }

    Tensor neg(const Tensor& input)
    {
        return unary_op(
            input, ops::detail::Neg{}, [](const Tensor&, const Tensor&) {
                return std::make_shared<autograd::detail::NegBackward>();
            });
    }

    Tensor abs(const Tensor& input)
    {
        return unary_op(
            input, ops::detail::Abs{}, [](const Tensor& x, const Tensor&) {
                return std::make_shared<autograd::detail::AbsBackward>(x);
            });
    }

    Tensor sign(const Tensor& input)
    {
        return unary_op(
            input, ops::detail::Sign{}, [](const Tensor&, const Tensor&) {
                return std::make_shared<autograd::detail::SignBackward>();
            });
    }

    // --- Rounding ---

    Tensor floor(const Tensor& input)
    {
        return unary_op(
            input, ops::detail::Floor{}, [](const Tensor&, const Tensor&) {
                return std::make_shared<autograd::detail::FloorBackward>();
            });
    }

    Tensor ceil(const Tensor& input)
    {
        return unary_op(
            input, ops::detail::Ceil{}, [](const Tensor&, const Tensor&) {
                return std::make_shared<autograd::detail::CeilBackward>();
            });
    }

    Tensor round(const Tensor& input)
    {
        return unary_op(
            input, ops::detail::Round{}, [](const Tensor&, const Tensor&) {
                return std::make_shared<autograd::detail::RoundBackward>();
            });
    }

    Tensor trunc(const Tensor& input)
    {
        return unary_op(
            input, ops::detail::Trunc{}, [](const Tensor&, const Tensor&) {
                return std::make_shared<autograd::detail::TruncBackward>();
            });
    }

    // --- Exponential, logarithmic, and root ---

    Tensor log(const Tensor& input)
    {
        return unary_op<ops::detail::Log, true>(
            input, ops::detail::Log{}, [](const Tensor& x, const Tensor&) {
                return std::make_shared<autograd::detail::LogBackward>(x);
            });
    }

    Tensor exp(const Tensor& input)
    {
        return unary_op<ops::detail::Exp, true>(
            input, ops::detail::Exp{}, [](const Tensor&, const Tensor& res) {
                return std::make_shared<autograd::detail::ExpBackward>(res);
            });
    }

    Tensor sqrt(const Tensor& input)
    {
        return unary_op<ops::detail::Sqrt, true>(
            input, ops::detail::Sqrt{}, [](const Tensor&, const Tensor& res) {
                return std::make_shared<autograd::detail::SqrtBackward>(res);
            });
    }

    // --- Trigonometric and hyperbolic ---

    Tensor sin(const Tensor& input)
    {
        return unary_op<ops::detail::Sin, true>(
            input, ops::detail::Sin{}, [](const Tensor& x, const Tensor&) {
                return std::make_shared<autograd::detail::SinBackward>(x);
            });
    }

    Tensor cos(const Tensor& input)
    {
        return unary_op<ops::detail::Cos, true>(
            input, ops::detail::Cos{}, [](const Tensor& x, const Tensor&) {
                return std::make_shared<autograd::detail::CosBackward>(x);
            });
    }

    Tensor tanh(const Tensor& input)
    {
        return unary_op<ops::detail::Tanh, true>(
            input, ops::detail::Tanh{}, [](const Tensor&, const Tensor& res) {
                return std::make_shared<autograd::detail::TanhBackward>(res);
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
