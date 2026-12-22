/**
 * @file views.hpp
 * @brief Autograd backward nodes for view and indexing operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"
#include "operations/detail/add_into_view.hpp"

#include <algorithm>
#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/views.hpp>
#include <optional>
#include <vector>

namespace lighter::autograd::detail
{
    /**
     * @brief Backward node for `reshape()` (and base for shape-only inverses).
     *
     * Restores the upstream gradient to the forward input's original shape via
     * `grad->reshape(input_shape_)`. Because reshaping only rearranges element
     * indices without scaling values, the vector-Jacobian product is an
     * exact inverse reshape.
     *
     * @note `input_shape_` is stored as `std::vector<std::ptrdiff_t>` to match
     *       the signature of @ref Tensor::reshape().
     */
    class ReshapeBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a node remembering the forward input shape.
         * @param input_shape Shape of the tensor passed to `reshape()`.
         */
        explicit ReshapeBackward(const std::vector<std::size_t>& input_shape)
            : AutogradNode()
            , input_shape_({})
        {
            std::for_each(
                input_shape.begin(), input_shape.end(), [this](auto item) {
                    input_shape_.push_back(static_cast<std::ptrdiff_t>(item));
                });
        }

        /**
         * @brief Reshapes `grad_output[0]` back to `input_shape_`.
         * @param grad_output Single-element vector holding the output gradient.
         * @return `{std::nullopt}` if `grad_output[0]` is null; otherwise the
         *         reshaped gradient tensor.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            return {grad->reshape(input_shape_)};
        }

    private:
        std::vector<std::ptrdiff_t> input_shape_;
    };

    /**
     * @brief Backward node for `flatten()`.
     *
     * Inherits @ref ReshapeBackward unchanged because reversing a flatten is
     * identical to reshaping the 1-D gradient back to the original input shape.
     */
    class FlattenBackward : public ReshapeBackward
    {
    public:
        /**
         * @brief Constructs a node remembering the pre-flatten shape.
         * @param input_shape Shape of the tensor passed to `flatten()`.
         */
        explicit FlattenBackward(const std::vector<std::size_t>& input_shape)
            : ReshapeBackward(input_shape)
        {}
    };

    /**
     * @brief Backward node for `T()` (full axis-reversal transpose).
     *
     * Reversing axis order is an involution (`T(T(x)) == x`), so no forward
     * metadata needs to be stored.
     */
    class TransposeBackward : public AutogradNode
    {
    public:
        /** @brief Constructs a stateless transpose backward node. */
        TransposeBackward()
            : AutogradNode()
        {}

        /**
         * @brief Transposes `grad_output[0]` back to the input axis order.
         * @param grad_output Single-element vector holding the output gradient.
         * @return `{std::nullopt}` if `grad_output[0]` is null; otherwise
         *         `{grad->T()}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            return {grad->T()};
        }
    };

    /**
     * @brief Backward node for `squeeze()`.
     *
     * Inherits @ref ReshapeBackward because restoring any removed size-1 axes
     * (whether one axis or all of them) reduces to reshaping back to the
     * recorded `input_shape`.
     */
    class SqueezeBackward : public ReshapeBackward
    {
    public:
        /**
         * @brief Constructs a node remembering the pre-squeeze shape.
         * @param input_shape Shape of the tensor passed to `squeeze()`.
         */
        explicit SqueezeBackward(const std::vector<std::size_t>& input_shape)
            : ReshapeBackward(input_shape)
        {}
    };

    /**
     * @brief Backward node for `unsqueeze()`.
     *
     * Removes the size-1 axis that the forward pass inserted at
     * `unsqueezed_dim_`.
     */
    class UnsqueezeBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a node remembering the inserted axis position.
         * @param unsqueezed_dim Normalized axis index that was inserted in the
         *                       forward pass.
         */
        explicit UnsqueezeBackward(std::ptrdiff_t unsqueezed_dim)
            : AutogradNode()
            , unsqueezed_dim_(unsqueezed_dim)
        {}

        /**
         * @brief Squeezes `grad_output[0]` along `unsqueezed_dim_`.
         * @param grad_output Single-element vector holding the output gradient.
         * @return `{std::nullopt}` if `grad_output[0]` is null; otherwise
         *         `{grad->squeeze(unsqueezed_dim_)}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            return {grad->squeeze(unsqueezed_dim_)};
        }

    private:
        std::ptrdiff_t unsqueezed_dim_;
    };

    /**
     * @brief Backward node for basic tensor indexing and slicing.
     *
     * Scatters the upstream gradient back into a zero-initialized tensor of the
     * original `input_shape_`, targeting the exact strided view produced by
     * replaying `indices_` via `lighter::detail::index_tensor()`.
     *
     * ```cpp
     * // Forward:  y = x[1:5:2, 0]
     * // Backward: grad_x = zeros_like(x)
     * //           grad_x[1:5:2, 0] += grad_y
     * ```
     *
     * @note When `grad->size() == 0` (e.g., an empty slice), the scatter step
     *       is skipped and the zero tensor is returned directly.
     * @note Because indexing replays `indices_` inside @ref NoGrad (set by the
     *       autograd engine), constructing `dst` does not record additional
     *       autograd nodes.
     */
    class IndexBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a node capturing the input shape and index specs.
         * @param input_shape Shape of the tensor that was indexed.
         * @param indices Sequence of integer, slice, and `NewAxis` indices
         *                supplied in the forward pass.
         */
        IndexBackward(std::vector<std::size_t> input_shape,
                      std::vector<lighter::detail::TensorIndex> indices)
            : AutogradNode()
            , input_shape_(std::move(input_shape))
            , indices_(std::move(indices))
        {}

        /**
         * @brief Scatters `grad_output[0]` into a zero tensor of
         *        `input_shape_`.
         * @param grad_output Single-element vector holding the output gradient.
         * @return `{std::nullopt}` if `grad_output[0]` is null; otherwise a
         *         tensor of shape `input_shape_` with `grad` added into the
         *         indexed view.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt};

            Tensor grad_input =
                Tensor::zeros(input_shape_, grad->dtype(), grad->device());
            if (grad->size() > 0)
            {
                Tensor dst =
                    lighter::detail::index_tensor(grad_input, indices_);
                ops::detail::add_into_view(dst, *grad);
            }

            return {std::move(grad_input)};
        }

    private:
        std::vector<std::size_t> input_shape_;
        std::vector<lighter::detail::TensorIndex> indices_;
    };
} // namespace lighter::autograd::detail
