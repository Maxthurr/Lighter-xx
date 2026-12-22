/**
 * @file autograd_engine.hpp
 * @brief Entry point for executing reverse-mode automatic differentiation.
 */

#pragma once

#include "autograd/autograd_node.hpp"

#include <lighter/core/tensor.hpp>
#include <memory>

namespace lighter::autograd::detail
{
    /**
     * @brief Runs reverse-mode backpropagation starting from @p root.
     *
     * Executes in two phases:
     * 1. **Discovery**: performs a 3-color DFS from @p root to validate all
     *    reachable edges, reject cycles, allocate per-node gradient buffers,
     *    and count incoming reverse-mode dependencies for every node.
     * 2. **Topological backward execution**: seeds @p root's output slot `0`
     *    with @p initial_gradient, then repeatedly pops ready nodes (those
     *    whose remaining dependency count has reached zero), validates their
     *    saved tensor versions, runs `backward()`, accumulates returned
     *    gradients into destination slots, and enqueues any destination whose
     *    dependency count hits zero.
     *
     * ```cpp
     * // Typical call from Tensor::backward():
     * lighter::autograd::detail::backward(grad_fn, grad_output);
     * ```
     *
     * @param root Starting node of the backward pass (the `grad_fn` of the
     *             tensor on which `backward()` was invoked).
     * @param initial_gradient Seed gradient placed into `root`'s output slot
     *                         `0`.
     * @throws std::invalid_argument If @p root is null or has zero outputs.
     * @throws std::logic_error If the reachable graph contains a cycle, an edge
     *                          targets a null node or out-of-range slot, a node
     *                          returns the wrong number of gradients, or a
     *                          dependency counter would underflow.
     * @throws std::runtime_error If any saved tensor required for gradient
     *                            computation was modified in place before its
     *                            node ran.
     *
     * @note Gradient recording is disabled via `NoGrad` for the entire
     *       backward traversal because higher-order differentiation is not
     *       currently supported.
     * @note Only output slot `0` of @p root is seeded by this entry point.
     */
    void backward(std::shared_ptr<AutogradNode> root,
                  const Tensor& initial_gradient);
} // namespace lighter::autograd::detail
