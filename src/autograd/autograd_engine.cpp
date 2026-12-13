#include "autograd_engine.hpp"

#include "autograd_edge.hpp"
#include "autograd_node.hpp"

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <memory>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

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

        void graph_dfs(GraphTask& graph,
                       std::unordered_set<AutogradNode*>& visited,
                       std::shared_ptr<AutogradNode> node)
        {
            if (!visited.insert(node.get()).second)
                return;

            NodeState node_state{node};
            node_state.grads.resize(node->output_count());
            graph.nodes.try_emplace(node.get(), std::move(node_state));

            for (const auto& edge : node->edges())
            {
                auto& node_state = graph.nodes[edge.grad_fn.get()];
                node_state.dependencies++;
                graph_dfs(graph, visited, edge.grad_fn);
            }
        }

        GraphTask discover(std::shared_ptr<AutogradNode> root)
        {
            GraphTask graph;
            std::unordered_set<AutogradNode*> visited;
            graph_dfs(graph, visited, root);
            return graph;
        }
    } // namespace

    void backward(std::shared_ptr<AutogradNode> root,
                  const Tensor& initial_gradient)
    {
        (void)initial_gradient;
        GraphTask graph = discover(root);

        // Register root
        auto& root_state = graph.nodes.at(root.get());
        root_state.grads[0] = initial_gradient;
        graph.ready_queue.push(root.get());

        // TODO BFS on the ready queue
        // TODO For each edge in the executed node, we decrease the
        // TODO corresponding dependency number
        // TODO If the dependency number goes to 0, the node goes in the ready
        // TODO queue
        throw std::logic_error("Not implemented yet");
    }
} // namespace lighter::autograd::detail
