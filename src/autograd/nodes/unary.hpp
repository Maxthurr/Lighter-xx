/**
 * @file unary.hpp
 * @brief Autograd backward nodes for unary elementwise arithmetic operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"

#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <optional>

namespace lighter::autograd::detail
{
    /**
     * @brief Backward node for elementwise negation (`-input`).
     *
     * Propagates `-grad_output[0]`.
     */
    class NegBackward : public AutogradNode
    {
    public:
        NegBackward() = default;

        /**
         * @brief Returns the negation of `grad_output[0]`.
         * @param grad_output Single-element vector holding the output gradient.
         * @return `{std::nullopt}` if `grad_output[0]` is null; otherwise
         *         `{neg(*grad_output[0])}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            return {grad ? std::optional<Tensor>(neg(*grad)) : std::nullopt};
        }
    };
} // namespace lighter::autograd::detail
