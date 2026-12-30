/**
 * @file autograd_node.hpp
 * @brief Base class and supporting types for autograd computation graph nodes.
 */

#pragma once

#include "autograd/autograd_edge.hpp"
#include "autograd/version_counter.hpp"

#include <cstddef>
#include <format>
#include <lighter/core/tensor.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lighter::autograd::detail
{
    /**
     * @brief Ordered collection of optional gradient tensors.
     *
     * Used for both inputs and outputs of `AutogradNode::backward()`:
     * - As `grad_output`, entry `k` is the accumulated gradient with respect to
     *   the forward operation's `k`-th output (or `std::nullopt` if no path
     *   contributed a gradient to that slot).
     * - As a return value, entry `i` is the gradient to propagate along
     *   `edges()[i]` (or `std::nullopt` to skip accumulation on that edge
     *   while still decrementing its destination's dependency count).
     */
    using Gradients = std::vector<std::optional<Tensor>>;

    /**
     * @brief Snapshot of a tensor's version counter at forward-pass time.
     *
     * Stored inside nodes whose gradient formula depends on saved tensor
     * values (such as multiplication or division). Before invoking
     * `backward()`, the engine compares `version_counter->count()` against
     * `expected_version` to catch silent in-place mutations that would
     * corrupt the computed gradient.
     */
    struct SavedTensorVersion
    {
        /** @brief Shared version counter attached to the saved tensor. */
        std::shared_ptr<VersionCounter> version_counter;

        /** @brief Counter value recorded when the node was constructed. */
        std::size_t expected_version;
    };

    /**
     * @brief Abstract base class for every node in the reverse-mode autograd
     *        graph.
     *
     * Each node represents the backward step of a forward operation (or a
     * gradient sink for leaf tensors via @ref AccumulateGrad). Subclasses
     * define the local vector-Jacobian product by implementing @ref backward().
     *
     * A node exposes two distinct arities that can easily be confused:
     * - `output_count()`: number of outputs produced by the forward operation
     *   (equals the expected size of `grad_output` passed to @ref backward()).
     * - `edges().size()`: number of differentiable inputs tracked by this node
     *   (equals the required size of the vector returned by @ref backward()).
     *
     * @note Outgoing `edges_` are fixed-arity and ordered to match the
     *       gradients returned by @ref backward(). For inputs with
     *       `requires_grad() == false`, the forward operation adds an empty
     *       edge (`Edge{nullptr, 0}`), and @ref backward() still returns a
     *       corresponding slot (typically `std::nullopt`). Subclasses can check
     *       @ref should_compute_input_grad() to skip unnecessary math.
     */
    class AutogradNode
    {
    public:
        /**
         * @brief Constructs a node with the given number of forward outputs.
         * @param output_count Number of output gradient slots expected by
         *                     @ref backward(). Must be at least 1.
         * @throws std::invalid_argument If @p output_count is zero.
         */
        explicit AutogradNode(std::size_t output_count = 1)
            : output_count_(output_count)
        {
            if (output_count_ == 0)
                throw std::invalid_argument(
                    "AutogradNode::AutogradNode: an autograd node must have "
                    "at least one output");
        }

        /** @brief Virtual destructor for polymorphic graph ownership. */
        virtual ~AutogradNode() = default;

        /**
         * @brief Computes input gradients from accumulated output gradients.
         *
         * @param grad_output Gradients with respect to each forward output.
         *                    Its length must equal @ref output_count().
         *                    Individual entries may be `std::nullopt`.
         * @return Gradients to propagate along @ref edges(), matching
         *         `edges().size()` in length and order.
         *
         * @note For sink nodes such as @ref AccumulateGrad that have no
         *       outgoing edges, this returns an empty vector `{}`.
         */
        virtual Gradients backward(const Gradients& grad_output) = 0;

        /**
         * @brief Returns the number of forward outputs tracked by this node.
         * @return Expected length of `grad_output` passed to @ref backward().
         */
        [[nodiscard]] std::size_t output_count() const noexcept
        {
            return output_count_;
        }

        /**
         * @brief Records a tensor version snapshot to validate before backward.
         *
         * Call this in a subclass constructor whenever the node retains a
         * tensor reference needed to evaluate @ref backward().
         *
         * @param version Counter handle and expected count captured during the
         *                forward pass.
         * @throws std::invalid_argument If @p version.version_counter is null.
         */
        void save_tensor_version(SavedTensorVersion version)
        {
            if (!version.version_counter)
                throw std::invalid_argument(
                    "AutogradNode::save_version: cannot save a null tensor "
                    "version counter");

            saved_tensor_versions_.push_back(std::move(version));
        }

        /**
         * @brief Verifies that no saved tensor was mutated in place since the
         *        forward pass.
         *
         * Called by the autograd engine immediately before invoking
         * @ref backward().
         *
         * @throws std::runtime_error If any saved tensor's current version
         *                            differs from its recorded version.
         */
        void validate_saved_tensor_versions() const
        {
            for (const auto& saved_version : saved_tensor_versions_)
            {
                if (saved_version.version_counter->count() !=
                    saved_version.expected_version)
                    throw std::runtime_error(
                        "AutogradNode::validate_saved_tensor_versions: a "
                        "tensor needed for gradient computation was modified "
                        "in place");
            }
        }

        /**
         * @brief Returns the outgoing edges to upstream producer nodes.
         * @return Read-only reference to the node's edge list.
         */
        [[nodiscard]] const std::vector<Edge>& edges() const noexcept
        {
            return edges_;
        }

        /**
         * @brief Appends an outgoing edge targeting an upstream producer node.
         *
         * @param edge Edge pointing to the node (and output slot) that supplied
         *             the next input, or `{nullptr, 0}` for an untracked input.
         *
         * @note No bounds validation is performed here; non-null edges are
         *       validated when the autograd engine discovers the graph.
         */
        void add_edge(struct Edge edge) { edges_.push_back(edge); }

        /**
         * @brief Reports whether the outgoing edge at @p index targets a
         *        non-null producer node.
         *
         * Subclasses may use this inside @ref backward() to avoid computing
         * gradients for untracked input slots.
         */
        [[nodiscard]] bool
        should_compute_input_grad(std::size_t index) const noexcept
        {
            return index < edges_.size() && edges_[index].grad_fn != nullptr;
        }

    protected:
        /**
         * @brief Ensures @p grad_output matches @ref output_count().
         *
         * Convenience check intended for subclasses at the start of
         * @ref backward().
         *
         * @param grad_output Gradient vector supplied by the engine.
         * @throws std::logic_error If `grad_output.size() != output_count()`.
         */
        inline void validate_grad_output(const Gradients& grad_output)
        {
            if (grad_output.size() != output_count())
                throw std::logic_error(std::format(
                    "AutogradNode::check_grad_output_count: expected {} "
                    "gradients but got {}",
                    output_count(), grad_output.size()));
        }

    private:
        std::size_t output_count_;
        std::vector<Edge> edges_;
        std::vector<SavedTensorVersion> saved_tensor_versions_;
    };
} // namespace lighter::autograd::detail
