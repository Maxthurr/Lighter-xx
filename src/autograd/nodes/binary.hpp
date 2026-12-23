/**
 * @file binary.hpp
 * @brief Autograd backward nodes for binary elementwise arithmetic operations.
 */

#pragma once

#include "autograd/autograd_node.hpp"
#include "autograd/autograd_tensor_access.hpp"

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
     * Propagates `grad_output[0]` unchanged (modulo broadcast reduction via
     * @ref sum_to_input_shape()) to each operand that required gradients.
     *
     * @note Only operands with `requires_grad == true` produce an entry in the
     *       returned @ref Gradients vector, matching the exact order of edges
     *       attached by the forward operation (`lhs` first if tracked, then
     *       `rhs` if tracked).
     */
    class AddBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs an addition backward node.
         * @param lhs_requires_grad Whether the left operand tracks gradients.
         * @param rhs_requires_grad Whether the right operand tracks gradients.
         * @param lhs_shape Optional shape to reduce the LHS gradient to (empty
         *                  skips reduction).
         * @param rhs_shape Optional shape to reduce the RHS gradient to (empty
         *                  skips reduction).
         */
        AddBackward(bool lhs_requires_grad, bool rhs_requires_grad,
                    std::vector<std::size_t> lhs_shape = {},
                    std::vector<std::size_t> rhs_shape = {})
            : AutogradNode()
            , lhs_requires_grad_(lhs_requires_grad)
            , rhs_requires_grad_(rhs_requires_grad)
            , lhs_shape_(std::move(lhs_shape))
            , rhs_shape_(std::move(rhs_shape))
        {}

        /**
         * @brief Returns reduced copies of `grad_output[0]` for tracked inputs.
         * @param grad_output Single-element vector holding the output gradient.
         * @return 0, 1, or 2 gradients matching the tracked operands in order.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            Gradients result;
            if (lhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         *grad, lhs_shape_)) :
                                     std::nullopt);
            if (rhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         *grad, rhs_shape_)) :
                                     std::nullopt);

            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
    };

    /**
     * @brief Backward node for elementwise subtraction (`lhs - rhs`).
     *
     * Propagates `+grad` to `lhs` and `-grad` to `rhs`, reducing each back to
     * its original shape via @ref sum_to_input_shape(). Only tracked operands
     * receive entries in the returned vector.
     */
    class SubBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a subtraction backward node.
         * @param lhs_requires_grad Whether the left operand tracks gradients.
         * @param rhs_requires_grad Whether the right operand tracks gradients.
         * @param lhs_shape Optional shape to reduce the LHS gradient to (empty
         *                  skips reduction).
         * @param rhs_shape Optional shape to reduce the RHS gradient to (empty
         *                  skips reduction).
         */
        SubBackward(bool lhs_requires_grad, bool rhs_requires_grad,
                    std::vector<std::size_t> lhs_shape = {},
                    std::vector<std::size_t> rhs_shape = {})
            : AutogradNode()
            , lhs_requires_grad_(lhs_requires_grad)
            , rhs_requires_grad_(rhs_requires_grad)
            , lhs_shape_(std::move(lhs_shape))
            , rhs_shape_(std::move(rhs_shape))
        {}

        /**
         * @brief Returns `+grad` for `lhs` and `-grad` for `rhs` when tracked.
         * @param grad_output Single-element vector holding the output gradient.
         * @return 0, 1, or 2 gradients matching the tracked operands in order.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            Gradients result;
            if (lhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         *grad, lhs_shape_)) :
                                     std::nullopt);
            if (rhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         -(*grad), rhs_shape_)) :
                                     std::nullopt);

            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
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
            , lhs_requires_grad_(lhs.requires_grad())
            , rhs_requires_grad_(rhs.requires_grad())
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
        {
            if (rhs_requires_grad_)
            {
                lhs_.emplace(lhs);
                save_tensor_version(AutogradTensorAccess::capture_version(lhs));
            }
            if (lhs_requires_grad_)
            {
                rhs_.emplace(rhs);
                save_tensor_version(AutogradTensorAccess::capture_version(rhs));
            }
        }

        /**
         * @brief Computes product-rule gradients for each tracked operand.
         * @param grad_output Single-element vector holding the output gradient.
         * @return 0, 1, or 2 gradients matching the tracked operands in order.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            Gradients result;
            if (lhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         (*rhs_) * (*grad), lhs_shape_)) :
                                     std::nullopt);
            if (rhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         (*lhs_) * (*grad), rhs_shape_)) :
                                     std::nullopt);

            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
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
            , lhs_requires_grad_(lhs.requires_grad())
            , rhs_requires_grad_(rhs.requires_grad())
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
        {
            if (rhs_requires_grad_)
            {
                lhs_.emplace(lhs);
                save_tensor_version(AutogradTensorAccess::capture_version(lhs));
            }
            if (lhs_requires_grad_ || rhs_requires_grad_)
            {
                rhs_.emplace(rhs);
                save_tensor_version(AutogradTensorAccess::capture_version(rhs));
            }
        }

        /**
         * @brief Computes quotient-rule gradients for each tracked operand.
         * @param grad_output Single-element vector holding the output gradient.
         * @return 0, 1, or 2 gradients matching the tracked operands in order.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            Gradients result;
            if (lhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         (*grad) / (*rhs_), lhs_shape_)) :
                                     std::nullopt);
            if (rhs_requires_grad_)
                result.push_back(
                    grad ? std::optional<Tensor>(sum_to_input_shape(
                               -((*grad) * (*lhs_)) / ((*rhs_) * (*rhs_)),
                               rhs_shape_)) :
                           std::nullopt);

            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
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
     * - `grad_rhs = grad_output * lhs^rhs * log(lhs)` when `rhs` requires grad
     *
     * @note Recomputes `pow(lhs_, rhs_)` during backward instead of storing
     *       the forward output to avoid a strong reference cycle with the
     *       output tensor's `grad_fn`. Both operands and their version
     *       counters are captured.
     */
    class PowBackward : public AutogradNode
    {
    public:
        /**
         * @brief Constructs a power backward node, saving both operands and
         *        capturing their version counters.
         * @param lhs Base operand from the forward power operation.
         * @param rhs Exponent operand from the forward power operation.
         */
        PowBackward(const Tensor& lhs, const Tensor& rhs)
            : AutogradNode()
            , lhs_requires_grad_(lhs.requires_grad())
            , rhs_requires_grad_(rhs.requires_grad())
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
            , lhs_(lhs)
            , rhs_(rhs)
        {
            save_tensor_version(AutogradTensorAccess::capture_version(lhs));
            save_tensor_version(AutogradTensorAccess::capture_version(rhs));
        }

        /**
         * @brief Computes power-rule gradients for each tracked operand.
         * @param grad_output Single-element vector holding the output gradient.
         * @return 0, 1, or 2 gradients matching the tracked operands in order.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            Gradients result;
            if (lhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         (*grad) * rhs_ * pow(lhs_, rhs_ - 1.0),
                                         lhs_shape_)) :
                                     std::nullopt);
            if (rhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         (*grad) * pow(lhs_, rhs_) * log(lhs_),
                                         rhs_shape_)) :
                                     std::nullopt);

            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
        Tensor lhs_;
        Tensor rhs_;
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
            , lhs_requires_grad_(lhs.requires_grad())
            , rhs_requires_grad_(rhs.requires_grad())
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
            Gradients result;
            if (lhs_requires_grad_)
            {
                if (!grad)
                    result.push_back(std::nullopt);
                else
                {
                    const Tensor mask = max_grad_mask(lhs_, rhs_);
                    result.push_back(
                        sum_to_input_shape((*grad) * mask, lhs_shape_));
                }
            }
            if (rhs_requires_grad_)
            {
                if (!grad)
                    result.push_back(std::nullopt);
                else
                {
                    const Tensor mask = max_grad_mask(rhs_, lhs_);
                    result.push_back(
                        sum_to_input_shape((*grad) * mask, rhs_shape_));
                }
            }
            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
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
            , lhs_requires_grad_(lhs.requires_grad())
            , rhs_requires_grad_(rhs.requires_grad())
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
            Gradients result;
            if (lhs_requires_grad_)
            {
                if (!grad)
                    result.push_back(std::nullopt);
                else
                {
                    const Tensor mask = min_grad_mask(lhs_, rhs_);
                    result.push_back(
                        sum_to_input_shape((*grad) * mask, lhs_shape_));
                }
            }
            if (rhs_requires_grad_)
            {
                if (!grad)
                    result.push_back(std::nullopt);
                else
                {
                    const Tensor mask = min_grad_mask(rhs_, lhs_);
                    result.push_back(
                        sum_to_input_shape((*grad) * mask, rhs_shape_));
                }
            }
            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
        Tensor lhs_;
        Tensor rhs_;
    };
} // namespace lighter::autograd::detail
