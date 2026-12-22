#pragma once

#include "autograd/autograd_node.hpp"

#include <algorithm>
#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/views.hpp>
#include <optional>
#include <vector>

namespace lighter::autograd::detail
{
    class ReshapeBackward : public AutogradNode
    {
    public:
        explicit ReshapeBackward(const std::vector<std::size_t>& input_shape)
            : AutogradNode()
            , input_shape_({})
        {
            std::for_each(
                input_shape.begin(), input_shape.end(), [this](auto item) {
                    input_shape_.push_back(static_cast<std::ptrdiff_t>(item));
                });
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            return {grad->reshape(input_shape_)};
        }

    private:
        std::vector<std::ptrdiff_t> input_shape_;
    };

    class FlattenBackward : public ReshapeBackward
    {
    public:
        explicit FlattenBackward(const std::vector<std::size_t>& input_shape)
            : ReshapeBackward(input_shape)
        {}
    };

    class TransposeBackward : public AutogradNode
    {
    public:
        TransposeBackward()
            : AutogradNode()
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            return {grad->T()};
        }
    };

    class SqueezeBackward : public ReshapeBackward
    {
    public:
        explicit SqueezeBackward(const std::vector<std::size_t>& input_shape)
            : ReshapeBackward(input_shape)
        {}
    };

    class UnsqueezeBackward : public AutogradNode
    {
    public:
        explicit UnsqueezeBackward(std::ptrdiff_t unsqueezed_dim)
            : AutogradNode()
            , unsqueezed_dim_(unsqueezed_dim)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            return {grad->squeeze(unsqueezed_dim_)};
        }

    private:
        std::ptrdiff_t unsqueezed_dim_;
    };
} // namespace lighter::autograd::detail
