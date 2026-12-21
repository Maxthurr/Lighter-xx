#pragma once

#include "autograd/autograd_node.hpp"

#include <cstddef>
#include <format>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/views.hpp>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lighter::autograd::detail
{
    class SumBackward : public AutogradNode
    {
    public:
        SumBackward(std::vector<std::size_t> input_shape,
                    std::vector<std::size_t> unsqueeze_dims = {})
            : AutogradNode()
            , input_shape_(std::move(input_shape))
            , unsqueeze_dims_(std::move(unsqueeze_dims))
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            if (grad_output.size() != output_count())
                throw std::logic_error(
                    std::format("Expected {} gradients but got {}",
                                output_count(), grad_output.size()));

            const auto& grad = grad_output[0];
            if (!grad.has_value())
                return {std::nullopt};

            Tensor expanded = *grad;
            for (const std::size_t dim : unsqueeze_dims_)
                expanded = unsqueeze(expanded, static_cast<std::ptrdiff_t>(dim));

            return {Tensor::zeros(input_shape_, expanded.dtype(),
                                  expanded.device()) +
                    expanded};
        }

    private:
        std::vector<std::size_t> input_shape_;
        std::vector<std::size_t> unsqueeze_dims_;
    };
} // namespace lighter::autograd::detail
