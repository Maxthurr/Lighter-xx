#pragma once

#include "autograd/autograd_node.hpp"
#include "operations/detail/add_into_view.hpp"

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

    class IndexBackward : public AutogradNode
    {
    public:
        IndexBackward(std::vector<std::size_t> input_shape,
                      std::vector<lighter::detail::TensorIndex> indices)
            : AutogradNode()
            , input_shape_(std::move(input_shape))
            , indices_(std::move(indices))
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            Tensor grad_input =
                Tensor::zeros(input_shape_, grad->dtype(), grad->device());
            if (grad->size() > 0)
            {
                Tensor dst =
                    lighter::detail::index_tensor(grad_input, indices_);
                ops::detail::add_into_view(dst, *grad);
            }

            return {std::move(grad_input)};
        }

    private:
        std::vector<std::size_t> input_shape_;
        std::vector<lighter::detail::TensorIndex> indices_;
    };
} // namespace lighter::autograd::detail
