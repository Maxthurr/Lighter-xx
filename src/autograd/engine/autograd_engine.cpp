/**
 * @file autograd_engine.cpp
 * @brief Graph discovery and Kahn-ordered reverse-mode execution engine.
 */

#include "autograd_engine.hpp"

#include "autograd/autograd_edge.hpp"
#include "autograd/autograd_node.hpp"
#include "autograd/autograd_tensor_access.hpp"

#include <cstddef>
#include <format>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <memory>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace lighter::autograd::detail
{
    namespace
    {
        /**
         * @brief Per-node bookkeeping tracked for a single `backward()` call.
         *
         * Stored inside @ref GraphTask::nodes and keyed by the raw
         * `AutogradNode*` pointer.
         */
        struct NodeState
        {
            /** @brief Owning handle keeping the node alive during backward. */
            std::shared_ptr<AutogradNode> grad_fn;

            /**
             * @brief Number of unresolved downstream edges targeting this node.
             *
             * When counter hits 0, the node is ready to be processed
             */
            std::size_t dependencies = 0;

            /**
             * @brief Accumulated gradients indexed by output slot.
             *
             * Sized to `grad_fn->output_count()` during discovery.
             */
            Gradients grads = {};
        };

        /**
         * @brief Transient execution state for one reverse-mode traversal.
         *
         * Holding all graph state in a local `GraphTask` guarantees that nodes
         * themselves remain stateless with respect to traversal progress.
         */
        struct GraphTask
        {
            /** @brief Map of reachable nodes to their execution state. */
            std::unordered_map<AutogradNode*, NodeState> nodes;

            /** @brief FIFO queue of nodes with zero remaining dependencies. */
            std::queue<AutogradNode*> ready_queue;
        };

        /**
         * @brief Three-color DFS visitation marker used for cycle detection.
         */
        enum class VisitState
        {
            UNVISITED,
            VISITING,
            VISITED
        };

        /**
         * @brief Recursively discovers reachable nodes, validates edges, and
         *        counts reverse-mode dependencies.
         *
         * ```text
         * // Diamond graph: y = (x + x)
         * //   AddBackward --(edge 0)--> AccumulateGrad(x)
         * //   AddBackward --(edge 1)--> AccumulateGrad(x)
         * // Result: AccumulateGrad(x).dependencies == 2
         * ```
         *
         * @param graph Destination task accumulating nodes and counts.
         * @param visit_states Three-color DFS state map keyed by raw node
         *                     pointer.
         * @param node Current node to explore; ignored if null.
         * @throws std::logic_error If a cycle is detected in the graph, or if
         * a non-null outgoing edge has an out-of-range `input_number`.
         */
        void
        graph_dfs(GraphTask& graph,
                  std::unordered_map<AutogradNode*, VisitState>& visit_states,
                  const std::shared_ptr<AutogradNode>& node)
        {
            if (!node)
                return;

            auto visit_state =
                visit_states.try_emplace(node.get(), VisitState::UNVISITED)
                    .first;
            if (visit_state->second == VisitState::VISITING)
                throw std::logic_error(
                    "backward: cycle detected in autograd graph");
            if (visit_state->second == VisitState::VISITED)
                return;
            visit_state->second = VisitState::VISITING;

            NodeState node_state{node};
            node_state.grads.resize(node->output_count());
            graph.nodes.try_emplace(node.get(), std::move(node_state));

            for (const auto& edge : node->edges())
            {
                if (!edge.grad_fn)
                    continue;
                if (edge.input_number >= edge.grad_fn->output_count())
                    throw std::logic_error(
                        "backward: invalid autograd edge input number");

                graph_dfs(graph, visit_states, edge.grad_fn);
                ++graph.nodes.at(edge.grad_fn.get()).dependencies;
            }

            visit_states.at(node.get()) = VisitState::VISITED;
        }

        /**
         * @brief Builds a @ref GraphTask containing all nodes reachable from
         *        @p root.
         *
         * @param root Starting node of the backward pass.
         * @return Populated @ref GraphTask with `ready_queue` still empty; the
         *         caller is responsible for seeding @p root's initial gradient
         *         and enqueueing it.
         */
        GraphTask discover(const std::shared_ptr<AutogradNode>& root)
        {
            GraphTask graph;
            std::unordered_map<AutogradNode*, VisitState> visit_states;
            graph_dfs(graph, visit_states, root);
            return graph;
        }

        /**
         * @brief Traverse the graph in topological order, processing nodes once
         * their dependencies have all been processed.
         *
         * For each popped node:
         * 1. Validates saved tensor versions before computing gradients.
         * 2. Calls `node->backward(node_state.grads)` and checks that the
         *    returned gradient count matches `node->edges().size()`.
         * 3. For every outgoing edge with a non-null destination, accumulates
         *    non-null gradients into the destination's target slot and
         *    decrements its `dependencies` count, enqueueing it once the count
         *    reaches zero. Empty edges (`edge.grad_fn == nullptr`) are skipped.
         *
         * @note When `input_grads[i]` is `std::nullopt`, gradient accumulation
         *       is skipped, **but** `destination.dependencies` is still
         *       decremented so downstream nodes are never starved.
         *
         * @param graph Graph to traverse, the graph root must already be in the
         * ready queue.
         * @throws std::runtime_error If a node detects an in-place mutation of
         *                            a saved tensor.
         * @throws std::logic_error If `input_grads.size() != edges.size()` or a
         *                          destination's dependency count would
         *                          underflow.
         */
        void graph_backward(GraphTask& graph)
        {
            while (!graph.ready_queue.empty())
            {
                auto* node = graph.ready_queue.front();
                graph.ready_queue.pop();

                auto& node_state = graph.nodes.at(node);

                node->validate_saved_tensor_versions();
                Gradients input_grads = node->backward(node_state.grads);
                const auto& edges = node->edges();

                if (input_grads.size() != edges.size())
                    throw std::logic_error(std::format(
                        "backward: invalid number of gradients. Expected {} "
                        "but got {}",
                        edges.size(), input_grads.size()));

                for (std::size_t i = 0; i < edges.size(); ++i)
                {
                    const auto& edge = edges[i];
                    if (!edge.grad_fn)
                        continue;

                    auto& destination = graph.nodes.at(edge.grad_fn.get());
                    auto& destination_grad =
                        destination.grads.at(edge.input_number);

                    if (input_grads[i])
                        AutogradTensorAccess::accumulate_gradient(
                            destination_grad, *input_grads[i]);

                    if (!destination.dependencies)
                        throw std::logic_error(
                            "backward: autograd dependency count underflow");

                    if (--destination.dependencies == 0)
                        graph.ready_queue.push(edge.grad_fn.get());
                }
            }
        }
    } // namespace

    void backward(std::shared_ptr<AutogradNode> root,
                  const Tensor& initial_gradient)
    {
        if (!root)
            throw std::invalid_argument(
                "backward: cannot process a null autograd root");
        if (!root->output_count())
            throw std::invalid_argument(
                "backward: autograd root has no outputs, cannot compute a "
                "gradient");

        GraphTask graph = discover(root);

        // Register root
        auto& root_state = graph.nodes.at(root.get());
        root_state.grads[0] = initial_gradient;
        graph.ready_queue.push(root.get());

        // TODO Allow higher order differenciation later
        NoGrad guard;
        graph_backward(graph);
    }
} // namespace lighter::autograd::detail
