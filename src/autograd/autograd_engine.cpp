#include "autograd_engine.hpp"

#include "autograd_edge.hpp"
#include "autograd_node.hpp"

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <memory>
#include <stdexcept>

namespace lighter::autograd::detail
{
    namespace
    {
        struct NodeState
        {
            std::shared_ptr<AutogradNode> grad_fn;
            std::size_t dependencies = 0;
            Gradients grads;
        };
    } // namespace

    void backward(const Gradients& grad_outputs)
    {
        (void)grad_outputs;
        throw std::logic_error("Not implemented yet");
    }
} // namespace lighter::autograd::detail
