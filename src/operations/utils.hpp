/**
 * @file utils.hpp
 * @brief Shared autograd-attachment, promotion, and validation helpers for
 *        `src/operations/`.
 */

#pragma once

#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"

#include <cstddef>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/transfer.hpp>
#include <optional>
#include <utility>
#include <vector>

namespace lighter::ops::detail
{
    /**
     * @brief Normalizes a possibly negative dimension index into `[0, rank)`.
     * @throws std::invalid_argument If @p dim is outside `[-rank, rank)`.
     */
    std::size_t normalize_dim(std::ptrdiff_t dim, std::size_t rank,
                              const char* op_name);

    /**
     * @brief Attaches a single-input autograd node to @p result when grad
     *        tracking is enabled for @p input.
     */
    template <typename MakeNode>
    void attach_unary_grad_fn(Tensor& result, const Tensor& input,
                              MakeNode&& make_node)
    {
        if (!autograd::detail::get_grad_enabled() || !input.requires_grad())
            return;

        auto grad_fn = std::forward<MakeNode>(make_node)();
        grad_fn->add_edge(
            autograd::detail::AutogradTensorAccess::make_edge(input));
        autograd::detail::AutogradTensorAccess::prepare_operation_result(
            result, input, false, std::move(grad_fn));
    }

    /**
     * @brief Attaches a two-input autograd node to @p result when grad
     *        tracking is enabled for @p lhs or @p rhs.
     */
    template <typename MakeNode>
    void attach_binary_grad_fn(Tensor& result, const Tensor& lhs,
                               const Tensor& rhs, MakeNode&& make_node)
    {
        if (!autograd::detail::get_grad_enabled() ||
            (!lhs.requires_grad() && !rhs.requires_grad()))
            return;

        auto grad_fn = std::forward<MakeNode>(make_node)();
        grad_fn->add_edge(
            autograd::detail::AutogradTensorAccess::make_edge(lhs));
        grad_fn->add_edge(
            autograd::detail::AutogradTensorAccess::make_edge(rhs));

        const Tensor& tracked_input = lhs.requires_grad() ? lhs : rhs;
        autograd::detail::AutogradTensorAccess::prepare_operation_result(
            result, tracked_input, false, std::move(grad_fn));
    }

    /**
     * @brief Attaches a multi-input autograd node to @p result when grad
     *        tracking is enabled for at least one tensor in @p inputs.
     */
    template <typename MakeNode>
    void attach_multi_grad_fn(Tensor& result, const std::vector<Tensor>& inputs,
                              MakeNode&& make_node)
    {
        if (!autograd::detail::get_grad_enabled())
            return;

        const Tensor* tracked = nullptr;
        for (const auto& t : inputs)
        {
            if (t.requires_grad())
            {
                tracked = &t;
                break;
            }
        }
        if (!tracked)
            return;

        auto grad_fn = std::forward<MakeNode>(make_node)();
        for (const auto& t : inputs)
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(t));
        autograd::detail::AutogradTensorAccess::prepare_operation_result(
            result, *tracked, false, std::move(grad_fn));
    }

    /**
     * @brief Promotes @p input to a floating-point dtype if needed and invokes
     *        `fn(promoted)`. Avoids copying @p input when already float.
     */
    template <typename Fn> Tensor with_float_input(const Tensor& input, Fn&& fn)
    {
        const DType target = dtype::detail::float_result_type(input.dtype());
        std::optional<Tensor> cast_input;
        if (input.dtype() != target)
            cast_input.emplace(input.to(target));
        const Tensor& promoted = cast_input ? *cast_input : input;
        return std::forward<Fn>(fn)(promoted);
    }

    /**
     * @brief Promotes @p lhs and @p rhs to @p target_dtype if needed and
     *        invokes `fn(lhs_p, rhs_p)`. Avoids copying tensors that already
     *        match @p target_dtype.
     */
    template <typename Fn>
    Tensor with_promoted_binary(const Tensor& lhs, const Tensor& rhs,
                                DType target_dtype, Fn&& fn)
    {
        std::optional<Tensor> lhs_cast;
        std::optional<Tensor> rhs_cast;
        if (lhs.dtype() != target_dtype)
            lhs_cast.emplace(lhs.to(target_dtype));
        if (rhs.dtype() != target_dtype)
            rhs_cast.emplace(rhs.to(target_dtype));

        const Tensor& lhs_p = lhs_cast ? *lhs_cast : lhs;
        const Tensor& rhs_p = rhs_cast ? *rhs_cast : rhs;
        return std::forward<Fn>(fn)(lhs_p, rhs_p);
    }
} // namespace lighter::ops::detail
