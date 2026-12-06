#pragma once

#include <lighter/core/tensor.hpp>
#include <optional>
#include <utility>
#include <vector>

namespace lighter::autograd::detail
{
    using Gradients = std::vector<std::optional<Tensor>>;

    class AutogradNode
    {
    public:
        explicit AutogradNode(std::vector<Tensor> inputs)
            : inputs_(std::move(inputs))
        {}

        virtual ~AutogradNode() = default;

        const std::vector<Tensor>& inputs() const noexcept { return inputs_; }
        virtual Gradients backward(const Tensor& grad_output) = 0;

    private:
        std::vector<Tensor> inputs_;
    };
} // namespace lighter::autograd::detail
