/**
 * @file indexing.hpp
 * @brief Autograd backward nodes for indexing operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"

#include <cstddef>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/indexing.hpp>
#include <optional>
#include <vector>

namespace lighter::autograd::detail
{
    /**
     * @brief Backward node for `gather(input, dim, index)`.
     *
     * Computes `zeros(input_shape).scatter_add_(dim_, index_, grad)`, routing
     * each upstream gradient element back to the input position it was
     * gathered from and summing contributions for duplicate indices.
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
         * @brief Computes the input gradient via @ref lighter::scatter_add_.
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

            NoGrad guard;

            Tensor grad_input =
                Tensor::zeros(input_shape_, grad->dtype(), grad->device());
            lighter::scatter_add_(grad_input, static_cast<std::ptrdiff_t>(dim_),
                                  index_, *grad);
            return {std::move(grad_input)};
        }

    private:
        Tensor index_;
        std::vector<std::size_t> input_shape_;
        std::size_t dim_;
    };
} // namespace lighter::autograd::detail
