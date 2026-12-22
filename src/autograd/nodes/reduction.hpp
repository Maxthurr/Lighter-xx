/**
 * @file reduction.hpp
 * @brief Autograd backward nodes for tensor reduction operations.
 */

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
    /**
     * @brief Backward node for summation reductions (`sum()`, `sum_to()`).
     *
     * Reverses a sum by re-inserting any reduced axes as size-1 dimensions
     * (in the ascending order recorded in `unsqueeze_dims_`) and broadcasting
     * the gradient back to `input_shape_` via addition with a zero tensor.
     *
     * ```cpp
     * // Forward:  y = sum(x, dim=1)   where x has shape (2, 3, 4)
     * //           y has shape (2, 4), unsqueeze_dims = {1}
     * // Backward: expanded = unsqueeze(grad_y, 1)   // shape (2, 1, 4)
     * //           grad_x   = zeros({2, 3, 4}) + expanded
     * ```
     *
     * @note `unsqueeze_dims_` must be ordered so that sequential
     *       `unsqueeze(expanded, dim)` calls match the original axis positions
     *       (typically sorted ascending).
     * @note When reducing all elements to a scalar with `unsqueeze_dims_`
     *       empty, `expanded` is already broadcast-compatible with any
     *       `input_shape_`.
     */
    class SumBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a node capturing the pre-reduction shape and
         *        dropped axes.
         * @param input_shape Shape of the tensor before summation.
         * @param unsqueeze_dims Axes removed during summation that must be
         *                       re-inserted as size-1 dims before broadcasting.
         */
        SumBackward(std::vector<std::size_t> input_shape,
                    std::vector<std::size_t> unsqueeze_dims = {})
            : AutogradNode()
            , input_shape_(std::move(input_shape))
            , unsqueeze_dims_(std::move(unsqueeze_dims))
        {}

        /**
         * @brief Broadcasts `grad_output[0]` back to `input_shape_`.
         * @param grad_output Single-element vector holding the output gradient.
         * @return `{std::nullopt}` if `grad_output[0]` is null; otherwise a
         *         tensor of shape `input_shape_` filled with the broadcast
         *         gradient values.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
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
