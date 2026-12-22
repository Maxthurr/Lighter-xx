/**
 * @file autograd_edge.hpp
 * @brief Directed dependency edge connecting nodes in the autograd graph.
 */

#pragma once

#include <cstddef>
#include <memory>

namespace lighter::autograd::detail
{
    class AutogradNode;

    /**
     * @brief Directed edge from a consumer node to the producer node that
     *        supplied one of its inputs.
     *
     * During backward execution, the autograd engine flows gradients along
     * edges in the reverse direction of the forward pass: after a node runs
     * `backward()`, the gradient produced at index `i` of its returned vector
     * is accumulated into slot `edges[i].input_number` of `edges[i].grad_fn`.
     *
     * ```cpp
     * // Forward: y = op(a, b)
     * // Edge 0 targets the producer of `a` (e.g., its AccumulateGrad if leaf).
     * // Edge 1 targets the producer of `b`.
     * node->add_edge(Edge{producer_a, 0});
     * node->add_edge(Edge{producer_b, 0});
     * ```
     *
     * @note The edge holds a `std::shared_ptr` to @ref grad_fn, keeping the
     *       upstream graph alive for as long as the downstream node (or its
     *       output tensor) remains reachable.
     * @note `input_number` is named from the perspective of the backward pass
     *       (it indexes the destination node's gradient buffer, i.e., its
     *       forward output slot in `[0, grad_fn->output_count())`).
     */
    struct Edge
    {
        /** @brief Destination node that receives the propagated gradient. */
        std::shared_ptr<AutogradNode> grad_fn;

        /**
         * @brief Zero-based slot index in @ref grad_fn's `grad_output` buffer.
         *
         * Must satisfy `input_number < grad_fn->output_count()`; the autograd
         * engine validates this invariant during graph discovery.
         */
        std::size_t input_number;
    };
} // namespace lighter::autograd::detail
