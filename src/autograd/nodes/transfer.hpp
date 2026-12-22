#pragma once

#include "autograd/autograd_node.hpp"

#include <lighter/core/device.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/transfer.hpp>
#include <optional>

namespace lighter::autograd::detail
{
    class CopyBackward : public AutogradNode
    {
    public:
        CopyBackward()
            : AutogradNode()
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            return grad_output;
        }
    };

    class ToDeviceBackward : public AutogradNode
    {
    public:
        explicit ToDeviceBackward(Device src_device)
            : AutogradNode()
            , src_device_(src_device)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            return {lighter::to(*grad, src_device_)};
        }

    private:
        Device src_device_;
    };
} // namespace lighter::autograd::detail
