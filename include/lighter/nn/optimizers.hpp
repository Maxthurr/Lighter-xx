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
                    throw std::invalid_argument("Invalid parameter list: list "
                                                "contains a null pointer.");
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
     * @brief Stochastic Gradient Descent (SGD) optimizer with optional momentum
     *        and L2 weight decay.
     *
     * For each parameter \f$\theta\f$ with gradient \f$g\f$:
     * \f[
     *   d = g + \lambda \theta, \quad
     *   b_t = \mu b_{t-1} + d, \quad
     *   \theta \leftarrow \theta - \eta b_t
     * \f]
     * (with \f$b_0 = d\f$ on the first step, and \f$b_t = d\f$ when momentum
     * \f$\mu = 0\f$).
     */
    class SGD : public Optimizer
    {
    public:
        /**
         * @brief Constructs an `SGD` optimizer.
         * @param params Non-null shared handles to the parameters to optimize.
         * @param lr Learning rate (must be non-negative).
         * @param momentum Momentum factor (defaults to `0.0`; must be
         *                 non-negative).
         * @param weight_decay L2 weight decay factor (defaults to `0.0`; must
         *                     be non-negative).
         * @throws std::invalid_argument If any handle in @p params is null or
         *         if @p lr, @p momentum, or @p weight_decay is negative.
         */
        SGD(std::vector<std::shared_ptr<Tensor>> params, double lr,
            double momentum = 0.0, double weight_decay = 0.0);

        /** @brief Performs one SGD update step over all parameters with grads.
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
} // namespace lighter::nn
