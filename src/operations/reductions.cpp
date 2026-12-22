#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "autograd/nodes/reduction.hpp"
#include "backends/cpu/operations/reduction.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/reduction.cuh"
#endif

#include "core/offset_calculator/offset_calculator.hpp"
#include "operations/functors/reduction_functors.hpp"

#include <cstddef>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/reductions.hpp>
#include <lighter/operations/views.hpp>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lighter
{
    namespace
    {
        std::vector<bool>
        normalize_reduce_dims(std::size_t ndim,
                              const std::vector<std::ptrdiff_t>& dims)
        {
            std::vector<bool> is_reduced(ndim, false);
            const auto signed_ndim = static_cast<std::ptrdiff_t>(ndim);

            for (std::ptrdiff_t raw_dim : dims)
            {
                std::ptrdiff_t dim =
                    raw_dim < 0 ? raw_dim + signed_ndim : raw_dim;
                if (dim < 0 || dim >= signed_ndim)
                    throw std::invalid_argument(
                        "Reduction dimension out of range");

                const auto idx = static_cast<std::size_t>(dim);
                if (is_reduced[idx])
                    throw std::invalid_argument(
                        "Duplicate dimension in reduction");
                is_reduced[idx] = true;
            }
            return is_reduced;
        }

        void attach_sum_grad_fn(Tensor& result, const Tensor& input,
                                std::vector<std::size_t> unsqueeze_dims)
        {
            if (!autograd::detail::get_grad_enabled() || !input.requires_grad())
                return;

            auto grad_fn = std::make_shared<autograd::detail::SumBackward>(
                input.shape(), std::move(unsqueeze_dims));
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(input));
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                result, input, false, std::move(grad_fn));
        }

        struct ReductionPlan
        {
            std::vector<std::size_t> out_shape;
            std::vector<std::size_t> kept_shape;
            std::vector<std::ptrdiff_t> kept_in_strides;
            std::vector<std::size_t> reduce_shape;
            std::vector<std::ptrdiff_t> reduce_in_strides;
            std::vector<std::size_t> unsqueeze_dims;
            std::size_t reduce_numel = 1;
        };

        ReductionPlan make_reduction_plan(const Tensor& input,
                                          const std::vector<bool>& is_reduced,
                                          bool keepdim)
        {
            ReductionPlan plan;
            const auto& in_shape = input.shape();
            const auto& in_strides = input.strides();

            for (std::size_t i = 0; i < input.ndim(); ++i)
            {
                if (is_reduced[i])
                {
                    if (keepdim)
                        plan.out_shape.push_back(1);
                    else
                        plan.unsqueeze_dims.push_back(i);

                    plan.reduce_shape.push_back(in_shape[i]);
                    plan.reduce_in_strides.push_back(in_strides[i]);
                    plan.reduce_numel *= in_shape[i];
                }
                else
                {
                    plan.out_shape.push_back(in_shape[i]);
                    plan.kept_shape.push_back(in_shape[i]);
                    plan.kept_in_strides.push_back(in_strides[i]);
                }
            }
            return plan;
        }

        void dispatch_sum(const Tensor& input, Tensor& output,
                          const std::vector<bool>& is_reduced,
                          const ReductionPlan& plan, bool keepdim)
        {
            const std::size_t ndim = input.ndim();
            std::vector<std::ptrdiff_t> out_in_strides(ndim, 0);
            std::vector<std::ptrdiff_t> kept_out_strides;
            kept_out_strides.reserve(plan.kept_shape.size());

            std::size_t out_axis = 0;
            for (std::size_t i = 0; i < ndim; ++i)
            {
                if (is_reduced[i])
                {
                    if (keepdim)
                        ++out_axis;
                }
                else
                {
                    const std::ptrdiff_t stride = output.strides()[out_axis++];
                    out_in_strides[i] = stride;
                    kept_out_strides.push_back(stride);
                }
            }

            detail::OffsetCalculator<2> in_offset_calc(
                input.shape(), {out_in_strides, input.strides()},
                {output.storage_offset(), input.storage_offset()});
            detail::OffsetCalculator<2> out_offset_calc(
                plan.kept_shape, {kept_out_strides, plan.kept_in_strides},
                {output.storage_offset(), input.storage_offset()});
            detail::OffsetCalculator<1> reduce_offset_calc(
                plan.reduce_shape, {plan.reduce_in_strides}, {0});

            dtype::dispatch(output.dtype(), [&]<typename T>() {
                if (output.device() == Device::CPU)
                    cpu::reduce<T>(static_cast<const T*>(input.data()),
                                   static_cast<T*>(output.data()),
                                   in_offset_calc, out_offset_calc,
                                   reduce_offset_calc, input.size(),
                                   output.size(), plan.reduce_numel,
                                   ops::detail::ReduceSum{});
                else if (output.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::reduce<T>(static_cast<const T*>(input.data()),
                                    static_cast<T*>(output.data()),
                                    in_offset_calc, out_offset_calc,
                                    reduce_offset_calc, input.size(),
                                    output.size(), plan.reduce_numel,
                                    ops::detail::ReduceSum{});
#else
                    throw std::logic_error("CUDA is not enabled");
#endif
                }
            });
        }
    } // namespace

    Tensor sum(const Tensor& input)
    {
        // Reduce all dimensions
        std::vector<std::ptrdiff_t> all_dims(input.ndim());
        std::iota(all_dims.begin(), all_dims.end(), std::ptrdiff_t{0});

        return sum(input, all_dims, false);
    }

    Tensor sum(const Tensor& input, std::ptrdiff_t dim, bool keepdim)
    {
        return sum(input, std::vector<std::ptrdiff_t>{dim}, keepdim);
    }

    Tensor sum(const Tensor& input, const std::vector<std::ptrdiff_t>& dims,
               bool keepdim)
    {
        if (dims.empty())
        {
            Tensor result = input.copy();
            attach_sum_grad_fn(result, input, {});
            return result;
        }

        const std::vector<bool> is_reduced =
            normalize_reduce_dims(input.ndim(), dims);
        ReductionPlan plan = make_reduction_plan(input, is_reduced, keepdim);

        Tensor output =
            Tensor::zeros(plan.out_shape, input.dtype(), input.device());
        if (input.size() > 0 && output.size() > 0)
            dispatch_sum(input, output, is_reduced, plan, keepdim);

        attach_sum_grad_fn(output, input, std::move(plan.unsqueeze_dims));
        return output;
    }

    Tensor mean(const Tensor& input)
    {
        // Reduce all dimensions
        std::vector<std::ptrdiff_t> all_dims(input.ndim());
        std::iota(all_dims.begin(), all_dims.end(), std::ptrdiff_t{0});

        return mean(input, all_dims, false);
    }

    Tensor mean(const Tensor& input, std::ptrdiff_t dim, bool keepdim)
    {
        return mean(input, std::vector<std::ptrdiff_t>{dim}, keepdim);
    }

    Tensor mean(const Tensor& input, const std::vector<std::ptrdiff_t>& dims,
                bool keepdim)
    {
        if (dims.empty())
            return sum(input, dims, keepdim);

        const std::vector<bool> is_reduced =
            normalize_reduce_dims(input.ndim(), dims);
        std::size_t reduce_numel = 1;
        for (std::size_t i = 0; i < input.ndim(); ++i)
            if (is_reduced[i])
                reduce_numel *= input.shape()[i];

        if (reduce_numel == 0)
            throw std::invalid_argument(
                "Cannot compute mean of empty reduction");

        return sum(input, dims, keepdim) / static_cast<double>(reduce_numel);
    }

    Tensor sum_to(const Tensor& input,
                  const std::vector<std::size_t>& target_shape)
    {
        const auto& in_shape = input.shape();
        if (in_shape == target_shape)
            return input;

        if (target_shape.size() > in_shape.size())
            throw std::invalid_argument(
                "Target shape has more dimensions than input tensor");

        const std::size_t leading_dims = in_shape.size() - target_shape.size();
        std::vector<std::ptrdiff_t> reduce_dims;
        for (std::size_t i = 0; i < leading_dims; ++i)
            reduce_dims.push_back(static_cast<std::ptrdiff_t>(i));

        for (std::size_t j = 0; j < target_shape.size(); ++j)
        {
            const std::size_t i = leading_dims + j;
            if (target_shape[j] != in_shape[i])
            {
                if (target_shape[j] != 1)
                    throw std::invalid_argument(
                        "Input shape cannot be reduced to target shape");

                reduce_dims.push_back(static_cast<std::ptrdiff_t>(i));
            }
        }

        Tensor result = [&] {
            NoGrad no_grad;
            Tensor res = sum(input, reduce_dims, true);

            // Remove leading dimensions
            for (std::size_t i = 0; i < leading_dims; ++i)
                res = squeeze(res, 0);

            return res;
        }();

        std::vector<std::size_t> leading_unsqueeze_dims(leading_dims);
        std::iota(leading_unsqueeze_dims.begin(), leading_unsqueeze_dims.end(),
                  std::size_t{0});
        attach_sum_grad_fn(result, input, std::move(leading_unsqueeze_dims));

        return result;
    }

    Tensor Tensor::sum() const
    {
        return lighter::sum(*this);
    }

    Tensor Tensor::sum(std::ptrdiff_t dim, bool keepdim) const
    {
        return lighter::sum(*this, dim, keepdim);
    }

    Tensor Tensor::sum(const std::vector<std::ptrdiff_t>& dims,
                       bool keepdim) const
    {
        return lighter::sum(*this, dims, keepdim);
    }

    Tensor Tensor::mean() const
    {
        return lighter::mean(*this);
    }

    Tensor Tensor::mean(std::ptrdiff_t dim, bool keepdim) const
    {
        return lighter::mean(*this, dim, keepdim);
    }

    Tensor Tensor::mean(const std::vector<std::ptrdiff_t>& dims,
                        bool keepdim) const
    {
        return lighter::mean(*this, dims, keepdim);
    }
} // namespace lighter
