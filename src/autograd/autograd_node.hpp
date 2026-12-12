#pragma once

#include "autograd/autograd_edge.hpp"

#include <lighter/core/tensor.hpp>
#include <optional>
#include <vector>

namespace lighter::autograd::detail
{
    using Gradients = std::vector<std::optional<Tensor>>;

    class AutogradNode
    {
    public:
        virtual ~AutogradNode() = default;

        virtual Gradients backward(const Gradients& grad_output) = 0;

        [[nodiscard]] const std::vector<Edge>& edges() const noexcept
        {
            return edges_;
        }

    private:
        std::vector<Edge> edges_;
    };
} // namespace lighter::autograd::detail
