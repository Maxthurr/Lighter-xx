/**
 * @file transfer.hpp
 * @brief Autograd backward nodes for copy and cross-device transfer operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"

#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/transfer.hpp>
#include <optional>

namespace lighter::autograd::detail
{
    /**
     * @brief Backward node for same-device deep copies (`clone()`).
     *
     * Acts as an identity pass-through for the incoming gradient while still
     * preserving the graph boundary between the original tensor and its copy.
     */
    class CopyBackward : public AutogradNode
    {
    public:
        CopyBackward()
            : AutogradNode()
        {}

        /**
         * @brief Returns @p grad_output unchanged.
         * @param grad_output Single-element vector holding the output gradient.
         * @return Copy of @p grad_output.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            return grad_output;
        }
    };

    /**
     * @brief Backward node for device and/or dtype transfers (`to(...)`).
     *
     * Moves and/or casts the incoming gradient back to the forward input's
     * original (`src_device_`, `src_dtype_`).
     */
    class ToBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a node targeting the forward input's device and
         *        dtype.
         * @param src_device Device on which the forward input tensor lived.
         * @param src_dtype Dtype of the forward input tensor.
         */
        ToBackward(Device src_device, DType src_dtype)
            : AutogradNode()
            , src_device_(src_device)
            , src_dtype_(src_dtype)
        {}

        /**
         * @brief Transfers and/or casts `grad_output[0]` back to
         *        (`src_device_`, `src_dtype_`).
         * @param grad_output Single-element vector holding the output gradient.
         * @return `{std::nullopt}` if `grad_output[0]` is null; otherwise
         *         `{grad->to(src_device_, src_dtype_)}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            return {grad->to(src_device_, src_dtype_)};
        }

    private:
        Device src_device_;
        DType src_dtype_;
    };
} // namespace lighter::autograd::detail
