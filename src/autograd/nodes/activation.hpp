/**
 * @file activation.hpp
 * @brief Autograd backward nodes for activation operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"
#include "autograd/saved_variable.hpp"

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <optional>

namespace lighter::autograd::detail
{
    /**
     * @brief Computes `grad` masked by `result > 0` (defined in
     *        `src/operations/activations.cpp`).
     * @param grad Upstream gradient tensor.
     * @param result Forward output of `relu`.
     * @return Gradient tensor with respect to the `relu` input.
     */
    Tensor relu_backward(const Tensor& grad, const Tensor& result);

    /**
     * @brief Computes `grad` scaled by `alpha` where `input <= 0` (defined in
     *        `src/operations/activations.cpp`).
     * @param grad Upstream gradient tensor.
     * @param input Saved forward input of `leaky_relu`.
     * @param alpha Negative slope passed to `leaky_relu`.
     * @return Gradient tensor with respect to the `leaky_relu` input.
     */
    Tensor leaky_relu_backward(const Tensor& grad, const Tensor& input,
                               double alpha);

    /**
     * @brief Computes `grad * alpha * exp(input)` where `input <= 0` (defined
     *        in `src/operations/activations.cpp`).
     * @param grad Upstream gradient tensor.
     * @param input Saved forward input of `elu`.
     * @param alpha Scale factor passed to `elu`.
     * @return Gradient tensor with respect to the `elu` input.
     */
    Tensor elu_backward(const Tensor& grad, const Tensor& input, double alpha);

    /** @brief Backward node for `relu(x)`; propagates `grad` where `result >
     * 0`, else `0`, using a detached @ref SavedVariable of the forward output.
     */
    class ReLUBackward : public AutogradNode
    {
    public:
        explicit ReLUBackward(const Tensor& result)
            : AutogradNode()
            , result_(result)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>(
                               relu_backward(*grad, result_.unpack())) :
                           std::nullopt};
        }

    private:
        SavedVariable result_;
    };

    /** @brief Backward node for `leaky_relu(x, alpha)`; saves the input so
     *         `alpha <= 0` is handled accurately. */
    class LeakyReLUBackward : public AutogradNode
    {
    public:
        LeakyReLUBackward(const Tensor& input, double alpha)
            : AutogradNode()
            , input_(input)
            , alpha_(alpha)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>(leaky_relu_backward(
                               *grad, input_.unpack(), alpha_)) :
                           std::nullopt};
        }

    private:
        SavedVariable input_;
        double alpha_;
    };

    /** @brief Backward node for `elu(x, alpha)`; propagates `grad` where
     *         `input > 0` and `grad * alpha * exp(input)` otherwise. */
    class ELUBackward : public AutogradNode
    {
    public:
        ELUBackward(const Tensor& input, double alpha)
            : AutogradNode()
            , input_(input)
            , alpha_(alpha)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>(
                               elu_backward(*grad, input_.unpack(), alpha_)) :
                           std::nullopt};
        }

    private:
        SavedVariable input_;
        double alpha_;
    };

    /** @brief Backward node for `sigmoid(x)`; propagates
     *         `grad * result * (1 - result)` using a detached
     *         @ref SavedVariable of the forward output. */
    class SigmoidBackward : public AutogradNode
    {
    public:
        explicit SigmoidBackward(const Tensor& result)
            : AutogradNode()
            , result_(result)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};
            const Tensor s = result_.unpack();
            return {std::optional<Tensor>((*grad) * s * (1.0 - s))};
        }

    private:
        SavedVariable result_;
    };

    /**
     * @brief Backward node for `softmax(x, dim)` using a detached
     *        @ref SavedVariable of the forward output.
     *
     * \f[
     *   \frac{\partial L}{\partial x_i} =
     *     s_i \left(g_i - \sum_j g_j s_j\right)
     * \f]
     */
    class SoftmaxBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a softmax backward node.
         * @param result Forward output tensor \f$s = \mathrm{softmax}(x)\f$.
         * @param dim Dimension along which softmax was computed.
         */
        SoftmaxBackward(const Tensor& result, std::ptrdiff_t dim)
            : AutogradNode()
            , result_(result)
            , dim_(dim)
        {}

        /**
         * @brief Propagates `grad_output[0]` through softmax.
         * @param grad_output Single-element vector holding the output gradient.
         * @return Gradient with respect to the input, or `{std::nullopt}` if
         *         `grad_output[0]` is null.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};
            const Tensor s = result_.unpack();
            return {s * (*grad - (*grad * s).sum(dim_, true))};
        }

    private:
        SavedVariable result_;
        std::ptrdiff_t dim_;
    };

    /**
     * @brief Backward node for `log_softmax(x, dim)` using a detached
     *        @ref SavedVariable of the forward output.
     *
     * \f[
     *   \frac{\partial L}{\partial x_i} = g_i - e^{y_i} \sum_j g_j
     * \f]
     */
    class LogSoftmaxBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a log-softmax backward node.
         * @param result Forward output tensor
         *               \f$y = \mathrm{log\_softmax}(x)\f$.
         * @param dim Dimension along which log-softmax was computed.
         */
        LogSoftmaxBackward(const Tensor& result, std::ptrdiff_t dim)
            : AutogradNode()
            , result_(result)
            , dim_(dim)
        {}

        /**
         * @brief Propagates `grad_output[0]` through log-softmax.
         * @param grad_output Single-element vector holding the output gradient.
         * @return Gradient with respect to the input, or `{std::nullopt}` if
         *         `grad_output[0]` is null.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};
            return {*grad - result_.unpack().exp() * grad->sum(dim_, true)};
        }

    private:
        SavedVariable result_;
        std::ptrdiff_t dim_;
    };
} // namespace lighter::autograd::detail
