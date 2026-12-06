#pragma once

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

        virtual const std::vector<Tensor>& inputs() const noexcept = 0;
        virtual Gradients backward(const Tensor& grad_output) = 0;

    private:
        std::vector<Tensor> inputs_;
    };
} // namespace lighter::autograd::detail
