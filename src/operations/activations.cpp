#include "operations/functors/activations.hpp"

#include "autograd/nodes/activation.hpp"
#include "operations/detail/binary_elementwise.hpp"
#include "operations/detail/unary_elementwise.hpp"
#include "operations/utils.hpp"

#include <cstddef>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/operations/activations.hpp>
#include <lighter/operations/reductions.hpp>
#include <memory>
#include <utility>

namespace lighter
{
    using detail::unary_op;
    using ops::detail::attach_unary_grad_fn;
    using ops::detail::with_float_input;

    Tensor relu(const Tensor& input)
    {
        return unary_op(
            input, ops::detail::ReLU{}, [](const Tensor&, const Tensor& res) {
                return std::make_shared<autograd::detail::ReLUBackward>(res);
            });
    }

    Tensor leaky_relu(const Tensor& input, double alpha)
    {
        return unary_op<ops::detail::LeakyReLU, true>(
            input, ops::detail::LeakyReLU{alpha},
            [alpha](const Tensor& x, const Tensor&) {
                return std::make_shared<autograd::detail::LeakyReLUBackward>(
                    x, alpha);
            });
    }

    Tensor elu(const Tensor& input, double alpha)
    {
        return unary_op<ops::detail::ELU, true>(
            input, ops::detail::ELU{alpha},
            [alpha](const Tensor& x, const Tensor&) {
                return std::make_shared<autograd::detail::ELUBackward>(x,
                                                                       alpha);
            });
    }

    Tensor sigmoid(const Tensor& input)
    {
        return unary_op<ops::detail::Sigmoid, true>(
            input, ops::detail::Sigmoid{},
            [](const Tensor&, const Tensor& res) {
                return std::make_shared<autograd::detail::SigmoidBackward>(res);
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
