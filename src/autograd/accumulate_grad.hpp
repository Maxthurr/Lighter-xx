#pragma once

#include "autograd_metadata.hpp"
#include "autograd_node.hpp"

#include <memory>
#include <stdexcept>
#include <utility>

namespace lighter::autograd::detail
{
    class AccumulateGrad : public AutogradNode
    {
    public:
        explicit AccumulateGrad(std::shared_ptr<AutogradState> state)
            : AutogradNode()
            , state_(std::move(state))

        {
            if (!state_)
                throw std::invalid_argument(
                    "Cannot initialize a gradient accumulator with a null "
                    "autograd state");
        }

        Gradients backward(const Gradients& grad_outputs) override;

    private:
        std::shared_ptr<AutogradState> state_;
    };
} // namespace lighter::autograd::detail
