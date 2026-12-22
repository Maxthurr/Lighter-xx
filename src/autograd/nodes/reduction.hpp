/**
 * @file reduction.hpp
 * @brief Autograd backward nodes for tensor reduction operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"
#include "autograd/autograd_tensor_access.hpp"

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

    Tensor extremum_grad(const Tensor& input, const Tensor& grad,
                         const std::vector<std::ptrdiff_t>& dims,
                         const std::vector<std::size_t>& unsqueeze_dims,
                         bool is_max);

    /**
     * @brief Backward node for `amax`/`amin` (`max`/`min` reductions).
     *
     * Routes the upstream gradient to elements matching the reduced extremum,
     * splitting evenly across ties (`grad / tie_count`).
     */
    class ExtremumBackward : public AutogradNode
    {
    public:
        ExtremumBackward(const Tensor& input,
                         std::vector<std::ptrdiff_t> dims,
                         std::vector<std::size_t> unsqueeze_dims, bool is_max)
            : AutogradNode()
            , input_(input)
            , dims_(std::move(dims))
            , unsqueeze_dims_(std::move(unsqueeze_dims))
            , is_max_(is_max)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(input));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            if (!grad.has_value())
                return {std::nullopt};

            return {extremum_grad(input_, *grad, dims_, unsqueeze_dims_,
                                  is_max_)};
        }

    private:
        Tensor input_;
        std::vector<std::ptrdiff_t> dims_;
        std::vector<std::size_t> unsqueeze_dims_;
        bool is_max_;
    };

    /** @brief Backward node for `amax` (`max(input)` reduction). */
    class AmaxBackward : public ExtremumBackward
    {
    public:
        AmaxBackward(const Tensor& input, std::vector<std::ptrdiff_t> dims,
                     std::vector<std::size_t> unsqueeze_dims)
            : ExtremumBackward(input, std::move(dims),
                               std::move(unsqueeze_dims), true)
        {}
    };

    /** @brief Backward node for `amin` (`min(input)` reduction). */
    class AminBackward : public ExtremumBackward
    {
    public:
        AminBackward(const Tensor& input, std::vector<std::ptrdiff_t> dims,
                     std::vector<std::size_t> unsqueeze_dims)
            : ExtremumBackward(input, std::move(dims),
                               std::move(unsqueeze_dims), false)
        {}
    };

    Tensor extremum_dim_grad(const Tensor& indices, const Tensor& grad,
                             const std::vector<std::size_t>& input_shape,
                             std::size_t dim, bool keepdim);

    /**
     * @brief Backward node for single-dim `max(input, dim)` / `min(input, dim)`.
     *
     * Scatters the upstream gradient into a zero tensor at the saved winning
     * `indices` along `dim`.
     */
    class ExtremumDimBackward : public AutogradNode
    {
    public:
        ExtremumDimBackward(Tensor indices,
                            std::vector<std::size_t> input_shape,
                            std::size_t dim, bool keepdim)
            : AutogradNode()
            , indices_(std::move(indices))
            , input_shape_(std::move(input_shape))
            , dim_(dim)
            , keepdim_(keepdim)
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);
            const auto& grad = grad_output[0];
            if (!grad.has_value())
                return {std::nullopt};

            return {extremum_dim_grad(indices_, *grad, input_shape_, dim_,
                                      keepdim_)};
        }

    private:
        Tensor indices_;
        std::vector<std::size_t> input_shape_;
        std::size_t dim_;
        bool keepdim_;
    };

    using MaxDimBackward = ExtremumDimBackward;
    using MinDimBackward = ExtremumDimBackward;
} // namespace lighter::autograd::detail
