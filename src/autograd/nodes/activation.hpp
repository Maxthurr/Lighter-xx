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
    /** @brief Computes `grad` masked by `result > 0` (defined in
     *         `src/operations/activations.cpp`). */
    Tensor relu_backward(const Tensor& grad, const Tensor& result);

    /** @brief Computes `grad` scaled by `alpha` where `input <= 0` (defined in
     *         `src/operations/activations.cpp`). */
    Tensor leaky_relu_backward(const Tensor& grad, const Tensor& input,
                               double alpha);

    /** @brief Computes `grad * alpha * exp(input)` where `input <= 0` (defined
     *         in `src/operations/activations.cpp`). */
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

    class SoftmaxBackward : public AutogradNode
    {
    public:
        SoftmaxBackward(const Tensor& result, std::ptrdiff_t dim)
            : AutogradNode()
            , result_(result)
            , dim_(dim)
        {}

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

    class LogSoftmaxBackward : public AutogradNode
    {
    public:
        LogSoftmaxBackward(const Tensor& result, std::ptrdiff_t dim)
            : AutogradNode()
            , result_(result)
            , dim_(dim)
        {}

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
