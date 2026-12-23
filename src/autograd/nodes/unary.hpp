/**
 * @file unary.hpp
 * @brief Autograd backward nodes for unary elementwise operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"
#include "autograd/autograd_tensor_access.hpp"
#include "autograd/saved_variable.hpp"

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
    /** @brief Backward node for `exp(x)`; propagates `grad * result` using a
     *         detached @ref SavedVariable of the forward output. */
    class ExpBackward : public AutogradNode
    {
    public:
        explicit ExpBackward(const Tensor& result)
            : AutogradNode()
            , result_(result)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>((*grad) * result_.unpack()) :
                           std::nullopt};
        }

    private:
        SavedVariable result_;
    };

    /** @brief Backward node for `sqrt(x)`; propagates `grad / (2 * result)`
     *         using a detached @ref SavedVariable of the forward output. */
    class SqrtBackward : public AutogradNode
    {
    public:
        explicit SqrtBackward(const Tensor& result)
            : AutogradNode()
            , result_(result)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>((*grad) /
                                                 (2.0 * result_.unpack())) :
                           std::nullopt};
        }

    private:
        SavedVariable result_;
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
    /** @brief Backward node for `tanh(x)`; propagates `grad * (1 - result^2)`
     *         using a detached @ref SavedVariable of the forward output. */
    class TanhBackward : public AutogradNode
    {
    public:
        explicit TanhBackward(const Tensor& result)
            : AutogradNode()
            , result_(result)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};
            const Tensor t = result_.unpack();
            return {std::optional<Tensor>((*grad) * (1.0 - t * t))};
        }

    private:
        SavedVariable result_;
    };
} // namespace lighter::autograd::detail
