/**
 * @file indexing.hpp
 * @brief Autograd backward nodes for indexing operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <optional>
#include <vector>

namespace lighter::autograd::detail
{
    /**
     * @brief Scatters @p grad back into a zero-initialized tensor of shape
     *        @p input_shape at the positions given by @p index along @p dim.
     *
     * Accumulates duplicate indices when `index.shape()[dim] > 1` (atomic add
     * on CPU/CUDA), and uses a non-atomic store fast path when
     * `index.shape()[dim] == 1`.
     *
     * @param grad Upstream gradient matching @p index's shape.
     * @param index `DType::INT64` gather indices saved from the forward pass.
     * @param input_shape Shape of the forward `input` tensor.
     * @param dim Normalized gather dimension in `[0, input_shape.size())`.
     * @return Gradient tensor with shape @p input_shape, @p grad's dtype, and
     *         @p grad's device.
     */
    Tensor gather_backward(const Tensor& grad, const Tensor& index,
                           const std::vector<std::size_t>& input_shape,
                           std::size_t dim);

    /**
     * @brief Backward node for `gather(input, dim, index)`.
     *
     * Routes each upstream gradient element back to the input position it was
     * gathered from along `dim_`, summing contributions when multiple output
     * elements read the same input element.
     */
    class GatherBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a gather backward node.
         * @param index `DType::INT64` indices used in the forward gather.
         * @param input_shape Shape of the forward `input` tensor.
         * @param dim Normalized gather dimension.
         */
        GatherBackward(Tensor index, std::vector<std::size_t> input_shape,
                       std::size_t dim)
            : AutogradNode()
            , index_(std::move(index))
            , input_shape_(std::move(input_shape))
            , dim_(dim)
        {}

        /**
         * @brief Computes the input gradient via @ref gather_backward().
         * @param grad_output Single-element vector holding the output gradient.
         * @return `{std::nullopt}` if the upstream gradient is null or the
         *         input slot is untracked; otherwise `{grad_input}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad || !should_compute_input_grad(0))
                return {std::nullopt};

            return {gather_backward(*grad, index_, input_shape_, dim_)};
        }

    private:
        Tensor index_;
        std::vector<std::size_t> input_shape_;
        std::size_t dim_;
    };
} // namespace lighter::autograd::detail
