/**
 * @file binary.hpp
 * @brief Autograd backward nodes for binary elementwise arithmetic operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"
#include "autograd/autograd_tensor_access.hpp"
#include "autograd/saved_variable.hpp"

#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/reductions.hpp>
#include <optional>

namespace lighter::autograd::detail
{
    /**
     * @brief Reduces a broadcasted gradient back to an operand's original
     *        shape, if needed.
     *
     * @param grad Gradient tensor in the broadcasted output shape.
     * @param shape Target operand shape, or empty `{}` as a sentinel meaning
     *              "already matches the operand shape — skip reduction".
     * @return @p grad unchanged when @p shape is empty; otherwise
     *         `sum_to(grad, shape)`.
     *
     * @note Because an empty vector is used as the no-op sentinel, callers
     *       handling 0-D scalar tensors that were broadcasted should pass the
     *       explicit target shape only when reduction is actually required
     *       (or rely on `sum_to` when `lhs_shape`/`rhs_shape` are populated).
     */
    inline Tensor sum_to_input_shape(const Tensor& grad,
                                     const std::vector<std::size_t>& shape)
    {
        return shape.empty() ? grad : sum_to(grad, shape);
    }

    /**
     * @brief Backward node for elementwise addition (`lhs + rhs`).
     *
     * Always returns `{grad_lhs, grad_rhs}`, reducing each active gradient back
     * to its operand shape via @ref sum_to_input_shape() and returning
     * `std::nullopt` for untracked slots.
     */
    class AddBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs an addition backward node.
         * @param lhs_shape Optional shape to reduce the LHS gradient to (empty
         *                  skips reduction).
         * @param rhs_shape Optional shape to reduce the RHS gradient to (empty
         *                  skips reduction).
         */
        explicit AddBackward(std::vector<std::size_t> lhs_shape = {},
                             std::vector<std::size_t> rhs_shape = {})
            : AutogradNode()
            , lhs_shape_(std::move(lhs_shape))
            , rhs_shape_(std::move(rhs_shape))
        {}

        /**
         * @brief Returns reduced copies of `grad_output[0]` for active slots.
         * @param grad_output Single-element vector holding the output gradient.
         * @return Two-element vector `{grad_lhs, grad_rhs}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt, std::nullopt};

            return {
                should_compute_input_grad(0) ?
                    std::optional<Tensor>(
                        sum_to_input_shape(*grad, lhs_shape_)) :
                    std::nullopt,
                should_compute_input_grad(1) ?
                    std::optional<Tensor>(
                        sum_to_input_shape(*grad, rhs_shape_)) :
                    std::nullopt,
            };
        }

    private:
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
    };

    /**
     * @brief Backward node for elementwise subtraction (`lhs - rhs`).
     *
     * Always returns `{grad_lhs, grad_rhs}`, propagating `+grad` to `lhs` and
     * `-grad` to `rhs` (reduced via @ref sum_to_input_shape()) and returning
     * `std::nullopt` for untracked slots.
     */
    class SubBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a subtraction backward node.
         * @param lhs_shape Optional shape to reduce the LHS gradient to (empty
         *                  skips reduction).
         * @param rhs_shape Optional shape to reduce the RHS gradient to (empty
         *                  skips reduction).
         */
        explicit SubBackward(std::vector<std::size_t> lhs_shape = {},
                             std::vector<std::size_t> rhs_shape = {})
            : AutogradNode()
            , lhs_shape_(std::move(lhs_shape))
            , rhs_shape_(std::move(rhs_shape))
        {}

        /**
         * @brief Returns `+grad` for `lhs` and `-grad` for `rhs` when active.
         * @param grad_output Single-element vector holding the output gradient.
         * @return Two-element vector `{grad_lhs, grad_rhs}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt, std::nullopt};

            return {
                should_compute_input_grad(0) ?
                    std::optional<Tensor>(
                        sum_to_input_shape(*grad, lhs_shape_)) :
                    std::nullopt,
                should_compute_input_grad(1) ?
                    std::optional<Tensor>(
                        sum_to_input_shape(-(*grad), rhs_shape_)) :
                    std::nullopt,
            };
        }

    private:
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
    };

    /**
     * @brief Backward node for elementwise multiplication (`lhs * rhs`).
     *
     * Computes:
     * - `dL/dlhs = sum_to(rhs * grad, lhs_shape)` when `lhs` requires grad
     * - `dL/drhs = sum_to(lhs * grad, rhs_shape)` when `rhs` requires grad
     *
     * Always returns `{grad_lhs, grad_rhs}`, using `std::nullopt` for untracked
     * slots.
     *
     * @note To avoid retaining unnecessary tensors, the constructor saves only
     *       the **opposite** operand for each tracked input (`lhs_` is saved
     *       only if `rhs` requires grad, and `rhs_` only if `lhs` requires
     *       grad). Every saved operand also registers its version counter so
     *       in-place mutation before `backward()` throws `std::runtime_error`.
     */
    class MulBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a multiplication backward node, saving only the
         *        operands needed for @ref backward() and capturing their
         *        version counters.
         * @param lhs Left operand from the forward multiplication.
         * @param rhs Right operand from the forward multiplication.
         */
        MulBackward(const Tensor& lhs, const Tensor& rhs)
            : AutogradNode()
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
        {
            if (rhs.requires_grad())
            {
                lhs_.emplace(lhs);
                save_tensor_version(AutogradTensorAccess::capture_version(lhs));
            }
            if (lhs.requires_grad())
            {
                rhs_.emplace(rhs);
                save_tensor_version(AutogradTensorAccess::capture_version(rhs));
            }
        }

        /**
         * @brief Computes product-rule gradients for each active slot.
         * @param grad_output Single-element vector holding the output gradient.
         * @return Two-element vector `{grad_lhs, grad_rhs}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt, std::nullopt};

            return {
                should_compute_input_grad(0) ?
                    std::optional<Tensor>(
                        sum_to_input_shape((*rhs_) * (*grad), lhs_shape_)) :
                    std::nullopt,
                should_compute_input_grad(1) ?
                    std::optional<Tensor>(
                        sum_to_input_shape((*lhs_) * (*grad), rhs_shape_)) :
                    std::nullopt,
            };
        }

    private:
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
        std::optional<Tensor> lhs_;
        std::optional<Tensor> rhs_;
    };

    /**
     * @brief Backward node for elementwise division (`lhs / rhs`).
     *
     * Computes:
     * - `dL/dlhs = sum_to(grad / rhs, lhs_shape)` when `lhs` requires grad
     * - `dL/drhs = sum_to(-(grad * lhs) / (rhs * rhs), rhs_shape)` when `rhs`
     *   requires grad
     *
     * @note `lhs_` is saved only when `rhs` requires grad, whereas `rhs_` is
     *       saved whenever **either** operand requires grad because it appears
     *       in both partial derivatives. Version counters are captured for
     *       every saved operand.
     */
    class DivBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a division backward node, saving required operands
         *        and capturing their version counters.
         * @param lhs Numerator operand from the forward division.
         * @param rhs Denominator operand from the forward division.
         */
        DivBackward(const Tensor& lhs, const Tensor& rhs)
            : AutogradNode()
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
        {
            if (rhs.requires_grad())
            {
                lhs_.emplace(lhs);
                save_tensor_version(AutogradTensorAccess::capture_version(lhs));
            }
            if (lhs.requires_grad() || rhs.requires_grad())
            {
                rhs_.emplace(rhs);
                save_tensor_version(AutogradTensorAccess::capture_version(rhs));
            }
        }

        /**
         * @brief Computes quotient-rule gradients for each active slot.
         * @param grad_output Single-element vector holding the output gradient.
         * @return Two-element vector `{grad_lhs, grad_rhs}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt, std::nullopt};

            return {
                should_compute_input_grad(0) ?
                    std::optional<Tensor>(
                        sum_to_input_shape((*grad) / (*rhs_), lhs_shape_)) :
                    std::nullopt,
                should_compute_input_grad(1) ?
                    std::optional<Tensor>(sum_to_input_shape(
                        -((*grad) * (*lhs_)) / ((*rhs_) * (*rhs_)),
                        rhs_shape_)) :
                    std::nullopt,
            };
        }

    private:
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
        std::optional<Tensor> lhs_;
        std::optional<Tensor> rhs_;
    };

    /**
     * @brief Backward node for element-wise power (`pow(lhs, rhs)`).
     *
     * Computes:
     * - `grad_lhs = grad_output * rhs * lhs^(rhs - 1)` when `lhs` requires grad
     * - `grad_rhs = grad_output * result * log(lhs)` when `rhs` requires grad
     *
     * Always returns `{grad_lhs, grad_rhs}`, using `std::nullopt` for untracked
     * slots.
     *
     * @note Uses @ref SavedVariable to retain only the tensors needed for each
     *       active branch (`result_` is saved detached to avoid a reference
     *       cycle with the output tensor's `grad_fn`).
     */
    class PowBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a power backward node, saving only the tensors
         *        needed for @ref backward() via @ref SavedVariable.
         * @param lhs Base operand from the forward power operation.
         * @param rhs Exponent operand from the forward power operation.
         * @param power_result Output tensor from the forward power operation.
         */
        PowBackward(const Tensor& lhs, const Tensor& rhs,
                    const Tensor& power_result)
            : AutogradNode()
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
        {
            if (lhs.requires_grad() || rhs.requires_grad())
                lhs_.emplace(lhs);
            if (lhs.requires_grad())
                rhs_.emplace(rhs);
            if (rhs.requires_grad())
                result_.emplace(power_result);
        }

        /**
         * @brief Computes power-rule gradients for each active slot.
         * @param grad_output Single-element vector holding the output gradient.
         * @return Two-element vector `{grad_lhs, grad_rhs}`.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         * @throws std::runtime_error If any saved tensor was modified in place.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt, std::nullopt};

            const bool need_lhs = should_compute_input_grad(0);
            const bool need_rhs = should_compute_input_grad(1);
            if (!need_lhs && !need_rhs)
                return {std::nullopt, std::nullopt};

            const Tensor lhs = lhs_->unpack();
            return {
                need_lhs ? std::optional<Tensor>(sum_to_input_shape(
                               (*grad) * rhs_->unpack() *
                                   pow(lhs, rhs_->unpack() - 1.0),
                               lhs_shape_)) :
                           std::nullopt,
                need_rhs ?
                    std::optional<Tensor>(sum_to_input_shape(
                        (*grad) * result_->unpack() * log(lhs), rhs_shape_)) :
                    std::nullopt,
            };
        }

    private:
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
        std::optional<SavedVariable> lhs_;
        std::optional<SavedVariable> rhs_;
        std::optional<SavedVariable> result_;
    };

    Tensor max_grad_mask(const Tensor& lhs, const Tensor& rhs);
    Tensor min_grad_mask(const Tensor& lhs, const Tensor& rhs);

    /** @brief Backward node for element-wise maximum (`max(lhs, rhs)`);
     *         splits gradients `0.5`/`0.5` on ties. */
    class MaxBackward : public AutogradNode
    {
    public:
        MaxBackward(const Tensor& lhs, const Tensor& rhs)
            : AutogradNode()
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
            , lhs_(lhs)
            , rhs_(rhs)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(lhs));
            save_tensor_version(AutogradTensorAccess::capture_version(rhs));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt, std::nullopt};

            return {
                should_compute_input_grad(0) ?
                    std::optional<Tensor>(sum_to_input_shape(
                        (*grad) * max_grad_mask(lhs_, rhs_), lhs_shape_)) :
                    std::nullopt,
                should_compute_input_grad(1) ?
                    std::optional<Tensor>(sum_to_input_shape(
                        (*grad) * max_grad_mask(rhs_, lhs_), rhs_shape_)) :
                    std::nullopt,
            };
        }

    private:
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
        Tensor lhs_;
        Tensor rhs_;
    };

    /** @brief Backward node for element-wise minimum (`min(lhs, rhs)`);
     *         splits gradients `0.5`/`0.5` on ties. */
    class MinBackward : public AutogradNode
    {
    public:
        MinBackward(const Tensor& lhs, const Tensor& rhs)
            : AutogradNode()
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
            , lhs_(lhs)
            , rhs_(rhs)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(lhs));
            save_tensor_version(AutogradTensorAccess::capture_version(rhs));
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            if (!grad)
                return {std::nullopt, std::nullopt};

            return {
                should_compute_input_grad(0) ?
                    std::optional<Tensor>(sum_to_input_shape(
                        (*grad) * min_grad_mask(lhs_, rhs_), lhs_shape_)) :
                    std::nullopt,
                should_compute_input_grad(1) ?
                    std::optional<Tensor>(sum_to_input_shape(
                        (*grad) * min_grad_mask(rhs_, lhs_), rhs_shape_)) :
                    std::nullopt,
            };
        }

    private:
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
        Tensor lhs_;
        Tensor rhs_;
    };
} // namespace lighter::autograd::detail
