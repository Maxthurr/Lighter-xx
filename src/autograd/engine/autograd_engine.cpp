#include "autograd_engine.hpp"

#include "autograd/autograd_edge.hpp"
#include "autograd/autograd_node.hpp"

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
        struct NodeState
        {
            std::shared_ptr<AutogradNode> grad_fn;
            std::size_t dependencies = 0;
            Gradients grads = {};
        };

        struct GraphTask
        {
            std::unordered_map<AutogradNode*, NodeState> nodes;
            std::queue<AutogradNode*> ready_queue;
        };

        enum class VisitState
        {
            UNVISITED,
            VISITING,
            VISITED
        };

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
                throw std::logic_error("Cycle detected in autograd graph");
            if (visit_state->second == VisitState::VISITED)
                return;
            visit_state->second = VisitState::VISITING;

            NodeState node_state{node};
            node_state.grads.resize(node->output_count());
            graph.nodes.try_emplace(node.get(), std::move(node_state));

            for (const auto& edge : node->edges())
            {
                if (!edge.grad_fn)
                    throw std::logic_error(
                        "Invalid autograd edge destination node");
                if (edge.input_number >= edge.grad_fn->output_count())
                    throw std::logic_error(
                        "Invalid autograd edge input number");

                graph_dfs(graph, visit_states, edge.grad_fn);
                ++graph.nodes.at(edge.grad_fn.get()).dependencies;
            }

            visit_states.at(node.get()) = VisitState::VISITED;
        }

        GraphTask discover(const std::shared_ptr<AutogradNode>& root)
        {
            GraphTask graph;
            std::unordered_map<AutogradNode*, VisitState> visit_states;
            graph_dfs(graph, visit_states, root);
            return graph;
        }

        void graph_backward(GraphTask& graph)
        {
            while (!graph.ready_queue.empty())
            {
                auto* node = graph.ready_queue.front();
                graph.ready_queue.pop();

                auto& node_state = graph.nodes.at(node);

                Gradients input_grads = node->backward(node_state.grads);
                const auto& edges = node->edges();

                if (input_grads.size() != edges.size())
                    throw std::logic_error(std::format(
                        "Invalid number of gradients. Expected {} but got {}",
                        edges.size(), input_grads.size()));

                for (std::size_t i = 0; i < edges.size(); ++i)
                {
                    const auto& edge = edges[i];
                    auto& destination = graph.nodes.at(edge.grad_fn.get());
                    auto& destination_grad =
                        destination.grads.at(edge.input_number);

                    if (input_grads[i])
                    {
                        if (destination_grad)
                            *destination_grad += *input_grads[i];
                        else
                            destination_grad = std::move(input_grads[i]);
                    }

                    if (!destination.dependencies)
                        throw std::logic_error(
                            "Autograd dependency count underflow");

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
            throw std::invalid_argument("Cannot process a null autograd root");
        if (!root->output_count())
            throw std::invalid_argument(
                "Autograd root has no outputs, cannot compute a gradient");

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
