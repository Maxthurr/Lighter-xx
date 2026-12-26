/**
 * @file optimizers.hpp
 * @brief Optimizers for updating neural network parameters.
 */

#pragma once

#include <lighter/core/tensor.hpp>
#include <memory>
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
} // namespace lighter::nn
