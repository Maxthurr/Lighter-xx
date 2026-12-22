/**
 * @file unary.hpp
 * @brief Autograd backward nodes for unary elementwise operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"
#include "autograd/autograd_tensor_access.hpp"

#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <optional>

namespace lighter::autograd::detail
{
    /** @brief Backward node for negation (`-x`); propagates `-grad`. */
    class NegBackward : public AutogradNode
    {
    public:
        NegBackward() = default;

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>(neg(*grad)) : std::nullopt};
        }
    };

    /** @brief Backward node that propagates zeros matching `grad_output[0]`. */
    class ZeroBackward : public AutogradNode
    {
    public:
        ZeroBackward() = default;

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>(Tensor::zeros_like(*grad)) :
                           std::nullopt};
        }
    };

    using SignBackward = ZeroBackward;
    using FloorBackward = ZeroBackward;
    using CeilBackward = ZeroBackward;
    using RoundBackward = ZeroBackward;
    using TruncBackward = ZeroBackward;

    /** @brief Backward node for `abs(x)`; propagates `grad * sign(x)`. */
    class AbsBackward : public AutogradNode
    {
    public:
        explicit AbsBackward(const Tensor& input)
            : AutogradNode()
            , input_(input)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(input));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>((*grad) * sign(input_)) :
                           std::nullopt};
        }

    private:
        Tensor input_;
    };

    /** @brief Backward node for `log(x)`; propagates `grad / x`. */
    class LogBackward : public AutogradNode
    {
    public:
        explicit LogBackward(const Tensor& input)
            : AutogradNode()
            , input_(input)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(input));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>((*grad) / input_) :
                           std::nullopt};
        }

    private:
        Tensor input_;
    };

    /** @brief Backward node for `exp(x)`; propagates `grad * exp(x)`. */
    class ExpBackward : public AutogradNode
    {
    public:
        explicit ExpBackward(const Tensor& input)
            : AutogradNode()
            , input_(input)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(input));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>((*grad) * exp(input_)) :
                           std::nullopt};
        }

    private:
        Tensor input_;
    };

    /** @brief Backward node for `sqrt(x)`; propagates `grad / (2 * sqrt(x))`. */
    class SqrtBackward : public AutogradNode
    {
    public:
        explicit SqrtBackward(const Tensor& input)
            : AutogradNode()
            , input_(input)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(input));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ?
                        std::optional<Tensor>((*grad) / (2.0 * sqrt(input_))) :
                        std::nullopt};
        }

    private:
        Tensor input_;
    };

    /** @brief Backward node for `sin(x)`; propagates `grad * cos(x)`. */
    class SinBackward : public AutogradNode
    {
    public:
        explicit SinBackward(const Tensor& input)
            : AutogradNode()
            , input_(input)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(input));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>((*grad) * cos(input_)) :
                           std::nullopt};
        }

    private:
        Tensor input_;
    };

    /** @brief Backward node for `cos(x)`; propagates `-grad * sin(x)`. */
    class CosBackward : public AutogradNode
    {
    public:
        explicit CosBackward(const Tensor& input)
            : AutogradNode()
            , input_(input)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(input));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>(-(*grad) * sin(input_)) :
                           std::nullopt};
        }

    private:
        Tensor input_;
    };

    /** @brief Backward node for `tanh(x)`; propagates
     *         `grad * (1 - tanh(x)^2)`. */
    class TanhBackward : public AutogradNode
    {
    public:
        explicit TanhBackward(const Tensor& input)
            : AutogradNode()
            , input_(input)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(input));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};
            const Tensor t = tanh(input_);
            return {std::optional<Tensor>((*grad) * (1.0 - t * t))};
        }

    private:
        Tensor input_;
    };
} // namespace lighter::autograd::detail
