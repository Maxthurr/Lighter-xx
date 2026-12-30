/**
 * @file losses.hpp
 * @brief Loss function modules for `lighter::nn`.
 */

#pragma once

#include <cstddef>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/module.hpp>
#include <lighter/operations/activations.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/indexing.hpp>
#include <lighter/operations/reductions.hpp>
#include <stdexcept>

namespace lighter::nn
{
    /** @brief Specifies how per-element or per-sample losses are reduced. */
    enum class Reduction
    {
        /** @brief Return unreduced loss values. */
        NONE,
        /** @brief Sum all loss values into a scalar tensor. */
        SUM,
        /** @brief Average all loss values into a scalar tensor. */
        MEAN,
    };

    /**
     * @brief Base class for loss modules with a configurable @ref Reduction.
     */
    class Loss : public Module
    {
    public:
        /**
         * @brief Constructs a loss module with the given reduction mode.
         * @param reduction Reduction applied to the computed loss.
         * @throws std::invalid_argument If @p reduction is not a valid enum
         *         value.
         */
        explicit Loss(Reduction reduction = Reduction::MEAN)
            : reduction_(reduction)
        {
            if (reduction != Reduction::NONE && reduction != Reduction::SUM &&
                reduction != Reduction::MEAN)
                throw std::invalid_argument(
                    "Loss::Loss: Unknown reduction type");
        }

        /**
         * @brief Returns the configured reduction mode.
         * @return Current @ref Reduction value.
         */
        [[nodiscard]] Reduction reduction() const noexcept
        {
            return reduction_;
        }

    protected:
        /**
         * @brief Applies the configured reduction to @p loss.
         * @param loss Unreduced loss tensor.
         * @return Reduced loss tensor (or @p loss unchanged for
         *         `Reduction::NONE`).
         */
        Tensor reduce(const Tensor& loss) const
        {
            switch (reduction_)
            {
            case Reduction::NONE:
                return loss;
            case Reduction::SUM:
                return loss.sum();
            case Reduction::MEAN:
                return loss.mean();
            default:
                throw std::logic_error(
                    "Loss::apply_reduction: Unknown reduction type");
            }
        }

    private:
        Reduction reduction_;
    };

    /**
     * @brief Mean squared error (L2) loss.
     *
     * \f[
     *   \ell(x, y) = (x - y)^2
     * \f]
     */
    class MSELoss : public Loss
    {
    public:
        using Loss::Loss;

        /**
         * @brief Computes the squared error loss between @p input and @p
         *        target.
         * @param input Predicted tensor.
         * @param target Target tensor (same shape, dtype, and device as
         *               @p input).
         * @return Reduced loss tensor.
         */
        Tensor forward(const Tensor& input, const Tensor& target) const
        {
            const Tensor diff = input - target;
            return reduce(diff * diff);
        }
    };

    /**
     * @brief Mean absolute error (L1) loss.
     *
     * \f[
     *   \ell(x, y) = |x - y|
     * \f]
     */
    class L1Loss : public Loss
    {
    public:
        using Loss::Loss;

        /**
         * @brief Computes the absolute error loss between @p input and @p
         *        target.
         * @param input Predicted tensor.
         * @param target Target tensor (same shape, dtype, and device as
         *               @p input).
         * @return Reduced loss tensor.
         */
        Tensor forward(const Tensor& input, const Tensor& target) const
        {
            return reduce((input - target).abs());
        }
    };

    /**
     * @brief Binary cross-entropy loss for probabilities in `[0, 1]`.
     *
     * \f[
     *   \ell(p, y) = -\bigl(y \log(p) + (1 - y) \log(1 - p)\bigr)
     * \f]
     *
     * Clamps @p input to \f$[\varepsilon, 1 - \varepsilon]\f$ before taking
     * `log` to avoid `-inf` / `NaN`.
     */
    class BCELoss : public Loss
    {
    public:
        /**
         * @brief Constructs a `BCELoss` module.
         * @param eps Small clamping margin to keep logarithms finite.
         * @param reduction Reduction applied to the element-wise losses.
         */
        explicit BCELoss(double eps = 1e-7,
                         Reduction reduction = Reduction::MEAN)
            : Loss(reduction)
            , eps_(eps)
        {
            if (eps <= 0.0 || eps >= 0.5)
                throw std::invalid_argument(
                    "BCELoss::BCELoss: eps must be in the open interval "
                    "(0, 0.5)");
        }

        /**
         * @brief Computes binary cross-entropy between @p input probabilities
         *        and @p target labels.
         * @param input Predicted probabilities in `[0, 1]`.
         * @param target Binary or soft target tensor matching @p input.
         * @return Reduced loss tensor.
         */
        Tensor forward(const Tensor& input, const Tensor& target) const
        {
            const Tensor p =
                lighter::min(lighter::max(input, eps_), 1.0 - eps_);
            const Tensor loss =
                -(target * p.log() + (1.0 - target) * (1.0 - p).log());
            return reduce(loss);
        }

    private:
        double eps_;
    };

    /**
     * @brief Combines sigmoid and binary cross-entropy into a single
     *        numerically stable loss taking raw logits.
     *
     * \f[
     *   \ell(x, y) = \max(x, 0) - x y + \log\!\left(1 + e^{-|x|}\right)
     * \f]
     */
    class BCEWithLogitsLoss : public Loss
    {
    public:
        using Loss::Loss;

        /**
         * @brief Computes binary cross-entropy with logits.
         * @param logits Unnormalized scores.
         * @param target Binary or soft target tensor matching @p logits.
         * @return Reduced loss tensor.
         */
        Tensor forward(const Tensor& logits, const Tensor& target) const
        {
            const Tensor loss = lighter::max(logits, 0.0) - logits * target +
                                (1.0 + (-logits.abs()).exp()).log();
            return reduce(loss);
        }
    };

    /**
     * @brief Negative log-likelihood loss for log-probabilities and integer
     *        class indices, built on @ref lighter::gather.
     *
     * \f[
     *   \ell(x, y) = -x_y
     * \f]
     */
    class NLLLoss : public Loss
    {
    public:
        /**
         * @brief Constructs an `NLLLoss` module.
         * @param dim Class dimension (supports negative indexing; defaults to
         *            `-1`).
         * @param reduction Reduction applied to the per-sample losses.
         */
        explicit NLLLoss(std::ptrdiff_t dim = -1,
                         Reduction reduction = Reduction::MEAN)
            : Loss(reduction)
            , dim_(dim)
        {}

        /**
         * @brief Computes NLL loss between @p log_probs and integer
         *        class-index @p target (`rank = log_probs.ndim() - 1`).
         * @param log_probs Log-probability tensor of rank `>= 1`.
         * @param target Integral class-index tensor with shape equal to
         *               @p log_probs's shape with @p dim removed.
         * @return Reduced loss tensor.
         */
        Tensor forward(const Tensor& log_probs, const Tensor& target) const
        {
            const Tensor gathered =
                lighter::gather(log_probs, dim_, target.unsqueeze(dim_));
            return reduce(-gathered.squeeze(dim_));
        }

        /**
         * @brief Returns the class dimension along which targets index.
         * @return Class dimension index.
         */
        [[nodiscard]] std::ptrdiff_t dim() const noexcept { return dim_; }

    private:
        std::ptrdiff_t dim_;
    };

    /**
     * @brief Cross-entropy loss from raw logits and either integer class-index
     *        targets or one-hot/probability targets.
     *
     * \f[
     *   \ell(x, y) = -\sum_{c} y_c \, \log\mathrm{softmax}(x)_c
     * \f]
     */
    class CrossEntropyLoss : public Loss
    {
    public:
        /**
         * @brief Constructs a `CrossEntropyLoss` module.
         * @param dim Class dimension (supports negative indexing; defaults to
         *            `-1`).
         * @param reduction Reduction applied to the per-sample losses.
         */
        explicit CrossEntropyLoss(std::ptrdiff_t dim = -1,
                                  Reduction reduction = Reduction::MEAN)
            : Loss(reduction)
            , dim_(dim)
        {}

        /**
         * @brief Computes cross-entropy between raw @p logits and either
         *        integer class-index @p target (`rank = logits.ndim() - 1`) or
         *        one-hot/probability @p target (`shape = logits.shape()`).
         * @param logits Unnormalized class scores.
         * @param target Class-index or one-hot/probability targets.
         * @return Reduced loss tensor.
         */
        Tensor forward(const Tensor& logits, const Tensor& target) const
        {
            const Tensor log_probs = lighter::log_softmax(logits, dim_);

            // Fast path for class-indices
            if (dtype::is_integral(target.dtype()) &&
                target.ndim() + 1 == logits.ndim())
                return NLLLoss(dim_, reduction())(log_probs, target);

            const Tensor per_sample = -(target * log_probs).sum(dim_);
            return reduce(per_sample);
        }

        /**
         * @brief Returns the class dimension along which log-softmax is
         *        computed.
         * @return Class dimension index.
         */
        [[nodiscard]] std::ptrdiff_t dim() const noexcept { return dim_; }

    private:
        std::ptrdiff_t dim_;
    };
} // namespace lighter::nn
