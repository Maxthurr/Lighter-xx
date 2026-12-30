#include "autograd/nodes/combine.hpp"

#include "backends/cpu/operations/combine.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/combine.cuh"
#endif
#include "operations/utils.hpp"

#include <cstddef>
#include <format>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/combine.hpp>
#include <lighter/operations/transfer.hpp>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lighter
{
    namespace
    {
        struct CatPlan
        {
            std::size_t cat_dim;
            std::size_t total_cat_size;
            DType dtype;
            Device device;
            std::vector<std::size_t> out_shape;
            std::vector<std::size_t> dim_sizes;
            bool any_requires_grad;
            bool any_dtype_mismatch;
        };

        using ops::detail::normalize_dim;

        CatPlan make_cat_plan(const std::vector<Tensor>& tensors,
                              std::ptrdiff_t dim)
        {
            if (tensors.empty())
                throw std::invalid_argument(
                    "cat: requires a non-empty list of tensors");

            const Tensor& first = tensors.front();
            const std::size_t rank = first.ndim();
            if (rank == 0)
                throw std::invalid_argument(
                    "cat: does not support 0-D scalar tensors");

            CatPlan plan{
                .cat_dim = normalize_dim(dim, rank, "cat"),
                .total_cat_size = 0,
                .dtype = first.dtype(),
                .device = first.device(),
                .out_shape = first.shape(),
                .dim_sizes = {},
                .any_requires_grad = false,
                .any_dtype_mismatch = false,
            };
            plan.dim_sizes.reserve(tensors.size());

            for (const auto& t : tensors)
            {
                if (t.device() != plan.device)
                    throw std::invalid_argument(
                        "cat: requires all tensors to share the same device");
                if (t.ndim() != rank)
                    throw std::invalid_argument(
                        "cat: requires all tensors to have the same rank");

                if (t.dtype() != plan.dtype)
                {
                    plan.dtype = dtype::promote_types(plan.dtype, t.dtype());
                    plan.any_dtype_mismatch = true;
                }

                for (std::size_t d = 0; d < rank; ++d)
                {
                    if (d != plan.cat_dim && t.shape()[d] != plan.out_shape[d])
                        throw std::invalid_argument(std::format(
                            "cat: shape mismatch on dimension {} ({} vs {})", d,
                            t.shape()[d], plan.out_shape[d]));
                }

                const std::size_t len = t.shape()[plan.cat_dim];
                plan.dim_sizes.push_back(len);
                plan.total_cat_size += len;
                plan.any_requires_grad =
                    plan.any_requires_grad || t.requires_grad();
            }

            plan.out_shape[plan.cat_dim] = plan.total_cat_size;
            return plan;
        }

        void dispatch_cat_copy(const Tensor& input, Tensor& result,
                               const CatPlan& plan, std::size_t outer,
                               std::size_t inner, std::size_t len,
                               std::size_t dim_offset)
        {
            dtype::dispatch(plan.dtype, [&]<typename T>() {
                const auto* src = static_cast<const T*>(input.data());
                auto* dst = static_cast<T*>(result.data());

                if (plan.device == Device::CPU)
                    cpu::cat_copy_input(src, dst, input.shape(),
                                        input.strides(), input.storage_offset(),
                                        outer, inner, len, plan.total_cat_size,
                                        dim_offset, input.is_contiguous());
                else if (plan.device == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::cat_copy_input(
                        src, dst, input.shape(), input.strides(),
                        input.storage_offset(), outer, inner, len,
                        plan.total_cat_size, dim_offset, input.is_contiguous());
#else
                    throw std::logic_error("cat: CUDA is not enabled");
#endif
                }
            });
        }

        void copy_cat_inputs(const std::vector<Tensor>& tensors, Tensor& result,
                             const CatPlan& plan)
        {
            if (result.size() == 0)
                return;

            std::size_t outer = 1;
            for (std::size_t d = 0; d < plan.cat_dim; ++d)
                outer *= plan.out_shape[d];

            std::size_t inner = 1;
            for (std::size_t d = plan.cat_dim + 1; d < plan.out_shape.size();
                 ++d)
                inner *= plan.out_shape[d];

            std::size_t dim_offset = 0;
            NoGrad guard;
            for (std::size_t i = 0; i < tensors.size(); ++i)
            {
                const std::size_t len = plan.dim_sizes[i];
                if (len == 0)
                    continue;

                dispatch_cat_copy(tensors[i], result, plan, outer, inner, len,
                                  dim_offset);
                dim_offset += len;
            }
        }

        void attach_cat_grad_fn(Tensor& result,
                                const std::vector<Tensor>& tensors,
                                CatPlan& plan)
        {
            if (!plan.any_requires_grad)
                return;

            ops::detail::attach_multi_grad_fn(result, tensors, [&] {
                return std::make_shared<autograd::detail::CatBackward>(
                    plan.cat_dim, std::move(plan.dim_sizes));
            });
        }
    } // namespace

    Tensor cat(const std::vector<Tensor>& tensors, std::ptrdiff_t dim)
    {
        CatPlan plan = make_cat_plan(tensors, dim);
        std::vector<Tensor> promoted_tensors;
        const std::vector<Tensor>* inputs = &tensors;
        if (plan.any_dtype_mismatch)
        {
            promoted_tensors.reserve(tensors.size());
            for (const auto& t : tensors)
                promoted_tensors.push_back(
                    t.dtype() == plan.dtype ? t : t.to(plan.dtype));
            inputs = &promoted_tensors;
        }

        Tensor result = Tensor::empty(plan.out_shape, plan.dtype, plan.device);
        copy_cat_inputs(*inputs, result, plan);
        attach_cat_grad_fn(result, *inputs, plan);
        return result;
    }

    Tensor stack(const std::vector<Tensor>& tensors, std::ptrdiff_t dim)
    {
        if (tensors.empty())
            throw std::invalid_argument(
                "stack: requires a non-empty list of tensors");

        const Tensor& first = tensors.front();
        const std::size_t stack_dim =
            normalize_dim(dim, first.ndim() + 1, "stack");

        std::vector<Tensor> unsqueezed;
        unsqueezed.reserve(tensors.size());
        for (const auto& t : tensors)
        {
            if (t.shape() != first.shape())
                throw std::invalid_argument(
                    "stack: requires all tensors to share the same shape");
            unsqueezed.push_back(
                t.unsqueeze(static_cast<std::ptrdiff_t>(stack_dim)));
        }

        return cat(unsqueezed, static_cast<std::ptrdiff_t>(stack_dim));
    }

    Tensor Tensor::cat(const std::vector<Tensor>& tensors, std::ptrdiff_t dim)
    {
        return lighter::cat(tensors, dim);
    }

    Tensor Tensor::stack(const std::vector<Tensor>& tensors, std::ptrdiff_t dim)
    {
        return lighter::stack(tensors, dim);
    }
} // namespace lighter
