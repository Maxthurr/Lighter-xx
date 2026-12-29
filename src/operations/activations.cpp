#include "operations/functors/activations.hpp"

#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "autograd/nodes/activation.hpp"
#include "operations/detail/binary_elementwise.hpp"
#include "operations/detail/unary_elementwise.hpp"

#include <cstddef>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/activations.hpp>
#include <lighter/operations/reductions.hpp>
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

    Tensor relu(const Tensor& input)
    {
        Tensor result = detail::unary_elementwise(input, ops::detail::ReLU{});
        attach_unary_grad_fn(result, input, [&result] {
            return std::make_shared<autograd::detail::ReLUBackward>(result);
        });
        return result;
    }

    Tensor leaky_relu(const Tensor& input, double alpha)
    {
        return with_float_input(input, [alpha](const Tensor& promoted) {
            Tensor result = detail::unary_elementwise(
                promoted, ops::detail::LeakyReLU{alpha});
            attach_unary_grad_fn(result, promoted, [&promoted, alpha] {
                return std::make_shared<autograd::detail::LeakyReLUBackward>(
                    promoted, alpha);
            });
            return result;
        });
    }

    Tensor elu(const Tensor& input, double alpha)
    {
        return with_float_input(input, [alpha](const Tensor& promoted) {
            Tensor result =
                detail::unary_elementwise(promoted, ops::detail::ELU{alpha});
            attach_unary_grad_fn(result, promoted, [&promoted, alpha] {
                return std::make_shared<autograd::detail::ELUBackward>(promoted,
                                                                       alpha);
            });
            return result;
        });
    }

    Tensor sigmoid(const Tensor& input)
    {
        return with_float_input(input, [](const Tensor& promoted) {
            Tensor result =
                detail::unary_elementwise(promoted, ops::detail::Sigmoid{});
            attach_unary_grad_fn(result, promoted, [&result] {
                return std::make_shared<autograd::detail::SigmoidBackward>(
                    result);
            });
            return result;
        });
    }

    Tensor softmax(const Tensor& input, std::ptrdiff_t dim)
    {
        return with_float_input(input, [dim](const Tensor& promoted) {
            Tensor result = [&] {
                NoGrad guard;

                // Shift by the max so exps's coefficients in `[0, 1)` to avoid
                // overflows
                Tensor shifted = promoted - promoted.amax(dim, true);
                Tensor exps = shifted.exp();
                return exps / exps.sum(dim, true);
            }();

            attach_unary_grad_fn(result, promoted, [&result, dim] {
                return std::make_shared<autograd::detail::SoftmaxBackward>(
                    result, dim);
            });

            return result;
        });
    }

    Tensor log_softmax(const Tensor& input, std::ptrdiff_t dim)
    {
        return with_float_input(input, [dim](const Tensor& promoted) {
            Tensor result = [&] {
                NoGrad guard;

                // Same as softmax reasoning
                Tensor shifted = promoted - promoted.amax(dim, true);
                return shifted - shifted.exp().sum(dim, true).log();
            }();

            attach_unary_grad_fn(result, promoted, [&result, dim] {
                return std::make_shared<autograd::detail::LogSoftmaxBackward>(
                    result, dim);
            });

            return result;
        });
    }

    namespace autograd::detail
    {
        Tensor relu_backward(const Tensor& grad, const Tensor& result)
        {
            return lighter::detail::binary_elementwise(
                grad, result, ops::detail::ReLUBackwardMask{});
        }

        Tensor leaky_relu_backward(const Tensor& grad, const Tensor& input,
                                   double alpha)
        {
            return lighter::detail::binary_elementwise(
                grad, input, ops::detail::LeakyReLUBackwardMask{alpha});
        }

        Tensor elu_backward(const Tensor& grad, const Tensor& input,
                            double alpha)
        {
            return lighter::detail::binary_elementwise(
                grad, input, ops::detail::ELUBackwardMask{alpha});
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
    } // namespace autograd::detail
} // namespace lighter
