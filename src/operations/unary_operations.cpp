#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "autograd/nodes/unary.hpp"
#include "operations/detail/unary_elementwise.hpp"
#include "operations/functors/unary_functors.hpp"

#include <lighter/core/dtype.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/transfer.hpp>
#include <memory>
#include <optional>
#include <utility>

namespace lighter
{
    namespace
    {
        template <typename MakeNode>
        void attach_unary_grad_fn(Tensor& result, const Tensor& input,
                                  MakeNode make_node)
        {
            if (!autograd::detail::get_grad_enabled() || !input.requires_grad())
                return;

            auto grad_fn = make_node();
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(input));
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                result, input, false, std::move(grad_fn));
        }
        template <typename Fn>
        Tensor with_float_input(const Tensor& input, Fn&& fn)
        {
            const DType target =
                dtype::detail::float_result_type(input.dtype());
            std::optional<Tensor> cast_input;
            if (input.dtype() != target)
                cast_input.emplace(input.to(target));
            const Tensor& promoted = cast_input ? *cast_input : input;
            return std::forward<Fn>(fn)(promoted);
        }
    } // namespace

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
