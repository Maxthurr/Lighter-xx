/**
 * @file optimizers.hpp
 * @brief Optimizers for updating neural network parameters.
 */

#pragma once

#include <lighter/core/tensor.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lighter::nn
{
    /**
     * @brief Base class for parameter optimizers.
     *
     * Holds shared handles to the parameters to update (typically from
     * @ref Module::parameters()) and provides gradient clearing via
     * @ref zero_grad().
     */
    class Optimizer
    {
    public:
        /**
         * @brief Constructs an optimizer over the given parameter handles.
         * @param params Non-null shared handles to the tensors to optimize.
         * @throws std::invalid_argument If any handle in @p params is null.
         */
        explicit Optimizer(std::vector<std::shared_ptr<Tensor>> params)
            : params_(std::move(params))
        {
            for (const auto& param : params_)
            {
                if (!param)
                    throw std::invalid_argument(
                        "Optimizer::Optimizer: parameter list contains a null "
                        "pointer.");
            }
        }

        virtual ~Optimizer() = default;

        /**
         * @brief Performs a single optimization step using accumulated
         *        gradients.
         */
        virtual void step() = 0;

        /**
         * @brief Clears gradients on all tracked parameters.
         *
         * Resets each parameter's optional gradient tensor (equivalent to
         * PyTorch's `set_to_none=True`).
         */
        void zero_grad();

    protected:
        /** @brief Shared handles to the tracked parameters. */
        std::vector<std::shared_ptr<Tensor>> params_;
    };

    /**
     * @brief Stochastic Gradient Descent (SGD) optimizer with optional
     * momentum and L2 weight decay.
     *
     * For each parameter \f$\theta\f$ with gradient \f$g\f$:
     * \f[
     *   d = g + \lambda \theta, \quad
     *   b_t = \mu b_{t-1} + d, \quad
     *   \theta \leftarrow \theta - \eta b_t
     * \f]
     * (with \f$b_0 = d\f$ on the first step, and \f$b_t = d\f$ when
     * momentum
     * \f$\mu = 0\f$).
     */
    class SGD : public Optimizer
    {
    public:
        /**
         * @brief Constructs an `SGD` optimizer.
         * @param params Non-null shared handles to the parameters to
         * optimize.
         * @param lr Learning rate (must be non-negative).
         * @param momentum Momentum factor (defaults to `0.0`; must be
         *                 non-negative).
         * @param weight_decay L2 weight decay factor (defaults to `0.0`;
         * must be non-negative).
         * @throws std::invalid_argument If any handle in @p params is null
         * or if @p lr, @p momentum, or @p weight_decay is negative.
         */
        SGD(std::vector<std::shared_ptr<Tensor>> params, double lr,
            double momentum = 0.0, double weight_decay = 0.0);

        /** @brief Performs one SGD update step over all parameters with
         * grads.
         */
        void step() override;

        /** @brief Returns the learning rate. */
        [[nodiscard]] double lr() const noexcept { return lr_; }
        /** @brief Returns the momentum factor. */
        [[nodiscard]] double momentum() const noexcept { return momentum_; }
        /** @brief Returns the weight decay factor. */
        [[nodiscard]] double weight_decay() const noexcept
        {
            return weight_decay_;
        }

    private:
        double lr_;
        double momentum_;
        double weight_decay_;
        std::vector<std::optional<Tensor>> velocities_;
    };

    /**
     * @brief Adaptive Moment Estimation (Adam) optimizer with optional L2
     *        weight decay.
     *
     * For each parameter \f$\theta\f$ with gradient \f$g\f$ at step
     * \f$t\f$:
     * \f[
     *   d = g + \lambda \theta, \quad
     *   m_t = \beta_1 m_{t-1} + (1 - \beta_1) d, \quad
     *   v_t = \beta_2 v_{t-1} + (1 - \beta_2) d^2
     * \f]
     * \f[
     *   \hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad
     *   \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad
     *   \theta \leftarrow \theta - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} +
     *   \varepsilon}
     * \f]
     */
    class Adam : public Optimizer
    {
    public:
        /**
         * @brief Constructs an `Adam` optimizer.
         * @param params Non-null shared handles to the parameters to
         * optimize.
         * @param lr Learning rate (defaults to `1e-3`; must be
         * non-negative).
         * @param beta1 Exponential decay rate for the first moment (in `[0,
         *              1)`).
         * @param beta2 Exponential decay rate for the second moment (in
         * `[0, 1)`).
         * @param eps Small constant added for numerical stability (must be
         *            positive).
         * @param weight_decay L2 weight decay factor (defaults to `0.0`;
         * must be non-negative).
         * @throws std::invalid_argument If any handle in @p params is null
         * or if any hyperparameter is out of range.
         */
        Adam(std::vector<std::shared_ptr<Tensor>> params, double lr = 1e-3,
             double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8,
             double weight_decay = 0.0);

        /** @brief Performs one Adam update step over all parameters with
         * grads.
         */
        void step() override;

        /** @brief Returns the learning rate. */
        [[nodiscard]] double lr() const noexcept { return lr_; }
        /** @brief Returns the first-moment decay factor. */
        [[nodiscard]] double beta1() const noexcept { return beta1_; }
        /** @brief Returns the second-moment decay factor. */
        [[nodiscard]] double beta2() const noexcept { return beta2_; }
        /** @brief Returns the numerical stability epsilon. */
        [[nodiscard]] double eps() const noexcept { return eps_; }
        /** @brief Returns the weight decay factor. */
        [[nodiscard]] double weight_decay() const noexcept
        {
            return weight_decay_;
        }

    private:
        double lr_;
        double beta1_;
        double beta2_;
        double eps_;
        double weight_decay_;
        std::size_t step_count_ = 0;
        std::vector<std::optional<Tensor>> m_;
        std::vector<std::optional<Tensor>> v_;
    };

    /**
     * @brief AdamW optimizer with decoupled weight decay.
     *
     * Shrinks each parameter \f$\theta\f$ directly before applying the Adam
     * update using the raw gradient \f$g\f$:
     * \f[
     *   \theta \leftarrow \theta (1 - \eta \lambda), \quad
     *   m_t = \beta_1 m_{t-1} + (1 - \beta_1) g, \quad
     *   v_t = \beta_2 v_{t-1} + (1 - \beta_2) g^2
     * \f]
     * \f[
     *   \hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad
     *   \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad
     *   \theta \leftarrow \theta - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} +
     *   \varepsilon}
     * \f]
     */
    class AdamW : public Optimizer
    {
    public:
        /**
         * @brief Constructs an `AdamW` optimizer.
         * @param params Non-null shared handles to the parameters to
         * optimize.
         * @param lr Learning rate (defaults to `1e-3`; must be
         * non-negative).
         * @param beta1 Exponential decay rate for the first moment (in `[0,
         *              1)`).
         * @param beta2 Exponential decay rate for the second moment (in
         * `[0, 1)`).
         * @param eps Small constant added for numerical stability (must be
         *            positive).
         * @param weight_decay Decoupled weight decay factor (defaults to
         *                     `0.01`; must be non-negative).
         * @throws std::invalid_argument If any handle in @p params is null
         * or if any hyperparameter is out of range.
         */
        AdamW(std::vector<std::shared_ptr<Tensor>> params, double lr = 1e-3,
              double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8,
              double weight_decay = 0.01);

        /** @brief Performs one AdamW update step over all parameters with
         *         grads.
         */
        void step() override;

        /** @brief Returns the learning rate. */
        [[nodiscard]] double lr() const noexcept { return lr_; }
        /** @brief Returns the first-moment decay factor. */
        [[nodiscard]] double beta1() const noexcept { return beta1_; }
        /** @brief Returns the second-moment decay factor. */
        [[nodiscard]] double beta2() const noexcept { return beta2_; }
        /** @brief Returns the numerical stability epsilon. */
        [[nodiscard]] double eps() const noexcept { return eps_; }
        /** @brief Returns the decoupled weight decay factor. */
        [[nodiscard]] double weight_decay() const noexcept
        {
            return weight_decay_;
        }

    private:
        double lr_;
        double beta1_;
        double beta2_;
        double eps_;
        double weight_decay_;
        std::size_t step_count_ = 0;
        std::vector<std::optional<Tensor>> m_;
        std::vector<std::optional<Tensor>> v_;
    };
} // namespace lighter::nn
