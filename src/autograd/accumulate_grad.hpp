/**
 * @file accumulate_grad.hpp
 * @brief Sink node that accumulates gradients into a leaf tensor's metadata.
 */

#pragma once

#include "autograd_metadata.hpp"
#include "autograd_node.hpp"

#include <memory>
#include <stdexcept>
#include <utility>

namespace lighter::autograd::detail
{
    /**
     * @brief Terminal autograd node attached to leaf tensors requiring grad.
     *
     * Unlike intermediate operation nodes, `AccumulateGrad` owns no outgoing
     * edges. When the autograd engine reaches it after all downstream paths
     * referencing the leaf have completed, @ref backward() adds the incoming
     * gradient into `state_->meta->grad` via
     * `AutogradTensorAccess::accumulate_gradient()`.
     *
     * @note Because `AutogradMeta::grad_accumulator` stores only a
     *       `std::weak_ptr<AccumulateGrad>`, multiple forward operations that
     *       consume the same leaf tensor share a single accumulator instance
     *       for as long as any graph references it, ensuring all contributions
     *       funnel through one node and one dependency counter.
     * @note Holding `state_` (a `std::shared_ptr<AutogradState>`) keeps the
     *       leaf's gradient metadata alive even if the original `Tensor` handle
     *       goes out of scope before `backward()` finishes.
     */
    class AccumulateGrad : public AutogradNode
    {
    public:
        /**
         * @brief Constructs an accumulator bound to a leaf tensor's state.
         * @param state Shared autograd state whose `meta->grad` receives
         *              accumulated gradients. Must be non-null.
         * @throws std::invalid_argument If @p state is null.
         */
        explicit AccumulateGrad(std::shared_ptr<AutogradState> state)
            : AutogradNode()
            , state_(std::move(state))

        {
            if (!state_)
                throw std::invalid_argument(
                    "AccumulateGrad::AccumulateGrad: cannot initialize a "
                    "gradient accumulator with a null autograd state");
        }

        /**
         * @brief Accumulates `grad_outputs[0]` into the bound leaf's `.grad`.
         *
         * Returns `{}` immediately without modifying `.grad` if the leaf no
         * longer requires gradients (`!meta->requires_grad`) or if
         * `grad_outputs[0]` is `std::nullopt`.
         *
         * @param grad_outputs Single-element vector containing the summed
         *                     gradient flowing into the leaf tensor.
         * @return Always an empty vector `{}` (no outgoing edges).
         * @throws std::invalid_argument If `grad_outputs.size() != 1`.
         * @throws std::logic_error If `state_->meta` is null.
         */
        Gradients backward(const Gradients& grad_outputs) override;

    private:
        std::shared_ptr<AutogradState> state_;
    };
} // namespace lighter::autograd::detail
