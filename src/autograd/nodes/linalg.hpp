/**
 * @file linalg.hpp
 * @brief Autograd backward nodes for linear algebra operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"
#include "autograd/saved_variable.hpp"

#include <lighter/core/tensor.hpp>
#include <lighter/operations/reductions.hpp>
#include <optional>

namespace lighter::autograd::detail
{
    /**
     * @brief Returns a tensor with its last two axes swapped (defined in
     *        `src/operations/linalg.cpp`).
     * @param tensor Input tensor with rank >= 2.
     * @return Transposed view for 2-D inputs, or a contiguous copy with the
     *         last two axes swapped for higher-rank inputs.
     */
    Tensor matmul_swap_last2(const Tensor& tensor);
    /**
     * @brief Backward node for matrix multiplication (`lhs @ rhs`).
     *
     * For 2-D inputs \f$A \in \mathbb{R}^{M \times K}\f$,
     * \f$B \in \mathbb{R}^{K \times N}\f$, and upstream gradient
     * \f$G = \frac{\partial L}{\partial C}\f$:
     *
     * \f[
     *   \frac{\partial L}{\partial A} = G B^\top, \qquad
     *   \frac{\partial L}{\partial B} = A^\top G
     * \f]
     *
     * When batch broadcasting is added, each active gradient should also be
     * reduced back to its operand's original shape with `sum_to`.
     */
    class MatmulBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a matrix-multiplication backward node.
         * @param lhs Left forward operand.
         * @param rhs Right forward operand.
         */
        MatmulBackward(const Tensor& lhs, const Tensor& rhs)
            : AutogradNode()
            , lhs_(lhs)
            , rhs_(rhs)
        {}

        /**
         * @brief Computes `{grad_lhs, grad_rhs}` for active input slots.
         * @param grad_output Single-element vector holding the output gradient.
         * @return Two-element vector `{grad_lhs, grad_rhs}` with `std::nullopt`
         *         for untracked slots.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt, std::nullopt};

            const Tensor lhs = lhs_.unpack();
            const Tensor rhs = rhs_.unpack();

            return {
                should_compute_input_grad(0) ?
                    std::optional<Tensor>(sum_to(
                        grad->matmul(matmul_swap_last2(rhs)), lhs.shape())) :
                    std::nullopt,
                should_compute_input_grad(1) ?
                    std::optional<Tensor>(sum_to(
                        matmul_swap_last2(lhs).matmul(*grad), rhs.shape())) :
                    std::nullopt,
            };
        }

    private:
        SavedVariable lhs_;
        SavedVariable rhs_;
    };
} // namespace lighter::autograd::detail
