#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "autograd/nodes/reduction.hpp"
#include "backends/cpu/operations/reduction.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/reduction.cuh"
#endif

#include "core/offset_calculator/offset_calculator.hpp"
#include "memory/fill_memory.hpp"
#include "operations/detail/binary_elementwise.hpp"
#include "operations/functors/binary_functors.hpp"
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
#include <type_traits>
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

        // Allocates an output tensor filled with Op::identity<T>() (e.g. -inf
        // for max, +inf for min). Uses fill_memory directly to avoid losing
        // int64 precision or overflowing through Tensor::full's double arg.
        template <typename Op>
        Tensor make_identity_output(const std::vector<std::size_t>& shape,
                                    DType dtype, Device device, Op)
        {
            Tensor output = Tensor::empty(shape, dtype, device);
            if (output.size() > 0)
            {
                dtype::dispatch(dtype, [&]<typename T>() {
                    const T identity = Op::template identity<T>();
                    memory::fill_memory(output.data(), dtype, &identity, device,
                                        output.size());
                });
            }
            return output;
        }

        // Attaches an AmaxBackward / AminBackward node to result when
        // autograd tracking is enabled for input.
        template <typename Node>
        void attach_extremum_grad_fn(Tensor& result, const Tensor& input,
                                     std::vector<std::ptrdiff_t> dims,
                                     std::vector<std::size_t> unsqueeze_dims)
        {
            if (!autograd::detail::get_grad_enabled() || !input.requires_grad())
                return;

            auto grad_fn = std::make_shared<Node>(input, std::move(dims),
                                                  std::move(unsqueeze_dims));
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(input));
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                result, input, false, std::move(grad_fn));
        }

        // Extracts output strides corresponding to non-reduced axes,
        // skipping size-1 axes retained by keepdim.
        std::vector<std::ptrdiff_t>
        collect_kept_out_strides(const std::vector<std::ptrdiff_t>& out_strides,
                                 const std::vector<bool>& is_reduced,
                                 bool keepdim)
        {
            std::vector<std::ptrdiff_t> kept_strides;
            kept_strides.reserve(out_strides.size());

            std::size_t out_axis = 0;
            for (const bool reduced : is_reduced)
            {
                if (reduced)
                {
                    if (keepdim)
                        ++out_axis;
                }
                else
                {
                    kept_strides.push_back(out_strides[out_axis++]);
                }
            }
            return kept_strides;
        }

        // Converts a possibly negative single dimension index into [0, ndim).
        std::size_t normalize_single_dim(std::size_t ndim,
                                         std::ptrdiff_t raw_dim)
        {
            const auto signed_ndim = static_cast<std::ptrdiff_t>(ndim);
            const std::ptrdiff_t dim =
                raw_dim < 0 ? raw_dim + signed_ndim : raw_dim;
            if (dim < 0 || dim >= signed_ndim)
                throw std::invalid_argument("Reduction dimension out of range");
            return static_cast<std::size_t>(dim);
        }

        // Attaches a MaxDimBackward / MinDimBackward node storing the winning
        // indices tensor when autograd tracking is enabled for input.
        template <typename BackwardNode>
        void attach_extremum_dim_grad_fn(Tensor& values, const Tensor& input,
                                         const Tensor& indices, std::size_t dim,
                                         bool keepdim)
        {
            if (!autograd::detail::get_grad_enabled() || !input.requires_grad())
                return;

            auto grad_fn = std::make_shared<BackwardNode>(
                indices, input.shape(), dim, keepdim);
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(input));
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                values, input, false, std::move(grad_fn));
        }

        // Computes offset calculators and launches CPU/CUDA generic reduce.
        template <typename Op>
        void dispatch_reduce(const Tensor& input, Tensor& output,
                             const std::vector<bool>& is_reduced,
                             const ReductionPlan& plan, bool keepdim, Op op)
        {
            const std::size_t ndim = input.ndim();
            std::vector<std::ptrdiff_t> out_in_strides(ndim, 0);
            const std::vector<std::ptrdiff_t> kept_out_strides =
                collect_kept_out_strides(output.strides(), is_reduced, keepdim);

            std::size_t kept_idx = 0;
            for (std::size_t i = 0; i < ndim; ++i)
                if (!is_reduced[i])
                    out_in_strides[i] = kept_out_strides[kept_idx++];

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
                                   output.size(), plan.reduce_numel, op);
                else if (output.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::reduce<T>(static_cast<const T*>(input.data()),
                                    static_cast<T*>(output.data()),
                                    in_offset_calc, out_offset_calc,
                                    reduce_offset_calc, input.size(),
                                    output.size(), plan.reduce_numel, op);
#else
                    throw std::logic_error("CUDA is not enabled");
#endif
                }
            });
        }

        // Computes offset calculators and launches CPU/CUDA single-dim
        // extremum reduction writing first-occurrence INT64 indices and,
        // when WriteValues is true, the extremum values.
        template <typename Op, bool WriteValues = true>
        void dispatch_reduce_with_index(const Tensor& input, Tensor* values,
                                        Tensor& indices,
                                        const std::vector<bool>& is_reduced,
                                        const ReductionPlan& plan, bool keepdim,
                                        Op op)
        {
            const std::vector<std::ptrdiff_t> kept_out_strides =
                collect_kept_out_strides(indices.strides(), is_reduced,
                                         keepdim);

            detail::OffsetCalculator<2> out_offset_calc(
                plan.kept_shape, {kept_out_strides, plan.kept_in_strides},
                {indices.storage_offset(), input.storage_offset()});
            detail::OffsetCalculator<1> reduce_offset_calc(
                plan.reduce_shape, {plan.reduce_in_strides}, {0});

            dtype::dispatch(input.dtype(), [&]<typename T>() {
                T* values_ptr =
                    WriteValues ? static_cast<T*>(values->data()) : nullptr;
                if (indices.device() == Device::CPU)
                    cpu::reduce_with_index<T, Op, WriteValues>(
                        static_cast<const T*>(input.data()), values_ptr,
                        static_cast<std::int64_t*>(indices.data()),
                        out_offset_calc, reduce_offset_calc, indices.size(),
                        plan.reduce_numel, op);
                else if (indices.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::reduce_with_index<T, Op, WriteValues>(
                        static_cast<const T*>(input.data()), values_ptr,
                        static_cast<std::int64_t*>(indices.data()),
                        out_offset_calc, reduce_offset_calc, indices.size(),
                        plan.reduce_numel, op);
#else
                    throw std::logic_error("CUDA is not enabled");
#endif
                }
            });
        }

        // Shared forward path for amax and amin (values only, tie-splitting
        // backward).
        template <typename Op, typename BackwardNode>
        Tensor reduce_extremum(const Tensor& input,
                               const std::vector<std::ptrdiff_t>& dims,
                               bool keepdim, Op op)
        {
            if (dims.empty())
            {
                Tensor result = input.copy();
                attach_extremum_grad_fn<BackwardNode>(result, input, {}, {});
                return result;
            }

            const std::vector<bool> is_reduced =
                normalize_reduce_dims(input.ndim(), dims);
            ReductionPlan plan =
                make_reduction_plan(input, is_reduced, keepdim);

            if (plan.reduce_numel == 0)
                throw std::invalid_argument(
                    "Cannot compute extremum of empty reduction");

            Tensor output = make_identity_output(plan.out_shape, input.dtype(),
                                                 input.device(), op);
            if (input.size() > 0 && output.size() > 0)
                dispatch_reduce(input, output, is_reduced, plan, keepdim, op);

            attach_extremum_grad_fn<BackwardNode>(
                output, input, dims, std::move(plan.unsqueeze_dims));
            return output;
        }

        // Shared forward path for single-dim max/min (WriteValues = true,
        // returns {values, indices} with scatter backward) and argmax/argmin
        // (WriteValues = false, allocates/returns only INT64 indices).
        template <typename Op, typename BackwardNode = void,
                  bool WriteValues = true>
        std::conditional_t<WriteValues, ExtremumResult, Tensor>
        reduce_extremum_with_index(const Tensor& input, std::ptrdiff_t raw_dim,
                                   bool keepdim, Op op)
        {
            const std::size_t dim = normalize_single_dim(input.ndim(), raw_dim);
            std::vector<bool> is_reduced(input.ndim(), false);
            is_reduced[dim] = true;

            ReductionPlan plan =
                make_reduction_plan(input, is_reduced, keepdim);
            if (plan.reduce_numel == 0)
                throw std::invalid_argument(
                    "Cannot compute extremum of empty reduction");

            Tensor indices =
                Tensor::empty(plan.out_shape, DType::INT64, input.device());

            if constexpr (WriteValues)
            {
                Tensor values = Tensor::empty(plan.out_shape, input.dtype(),
                                              input.device());
                if (indices.size() > 0)
                    dispatch_reduce_with_index<Op, true>(
                        input, &values, indices, is_reduced, plan, keepdim, op);

                attach_extremum_dim_grad_fn<BackwardNode>(
                    values, input, indices, dim, keepdim);
                return ExtremumResult{std::move(values), std::move(indices)};
            }
            else
            {
                if (indices.size() > 0)
                    dispatch_reduce_with_index<Op, false>(
                        input, nullptr, indices, is_reduced, plan, keepdim, op);
                return indices;
            }
        }

        // Scatters grad into a zero tensor of input_shape at the saved winning
        // indices along dim (backward for single-dim max / min).
        Tensor
        extremum_dim_grad_impl(const Tensor& indices, const Tensor& grad,
                               const std::vector<std::size_t>& input_shape,
                               std::size_t dim, bool keepdim)
        {
            Tensor out =
                Tensor::zeros(input_shape, grad.dtype(), grad.device());
            if (grad.size() == 0)
                return out;

            std::vector<bool> is_reduced(input_shape.size(), false);
            is_reduced[dim] = true;

            std::vector<std::size_t> kept_shape;
            std::vector<std::ptrdiff_t> kept_out_strides;
            for (std::size_t i = 0; i < input_shape.size(); ++i)
            {
                if (i != dim)
                {
                    kept_shape.push_back(input_shape[i]);
                    kept_out_strides.push_back(out.strides()[i]);
                }
            }
            const std::vector<std::ptrdiff_t> kept_grad_strides =
                collect_kept_out_strides(grad.strides(), is_reduced, keepdim);

            detail::OffsetCalculator<2> out_offset_calc(
                kept_shape, {kept_grad_strides, kept_out_strides},
                {grad.storage_offset(), out.storage_offset()});
            const std::ptrdiff_t dim_stride = out.strides()[dim];

            dtype::dispatch(out.dtype(), [&]<typename T>() {
                if (out.device() == Device::CPU)
                    cpu::scatter_dim_grad<T>(
                        static_cast<const T*>(grad.data()),
                        static_cast<const std::int64_t*>(indices.data()),
                        static_cast<T*>(out.data()), out_offset_calc,
                        dim_stride, grad.size());
                else if (out.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::scatter_dim_grad<T>(
                        static_cast<const T*>(grad.data()),
                        static_cast<const std::int64_t*>(indices.data()),
                        static_cast<T*>(out.data()), out_offset_calc,
                        dim_stride, grad.size());
#else
                    throw std::logic_error("CUDA is not enabled");
#endif
                }
            });

            return out;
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
            dispatch_reduce(input, output, is_reduced, plan, keepdim,
                            ops::detail::ReduceSum{});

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

    namespace autograd::detail
    {
        Tensor extremum_grad(const Tensor& input, const Tensor& grad,
                             const std::vector<std::ptrdiff_t>& dims,
                             const std::vector<std::size_t>& unsqueeze_dims,
                             bool is_max)
        {
            if (dims.empty())
                return grad;

            const Tensor reduced =
                is_max ? amax(input, dims, true) : amin(input, dims, true);
            const Tensor mask = lighter::detail::binary_elementwise(
                input, reduced, ops::detail::EqualMask{});
            const Tensor tie_count = sum(mask, dims, true);

            Tensor expanded = grad;
            for (const std::size_t dim : unsqueeze_dims)
                expanded =
                    unsqueeze(expanded, static_cast<std::ptrdiff_t>(dim));

            return mask * (expanded / tie_count);
        }

        Tensor extremum_dim_grad(const Tensor& indices, const Tensor& grad,
                                 const std::vector<std::size_t>& input_shape,
                                 std::size_t dim, bool keepdim)
        {
            return extremum_dim_grad_impl(indices, grad, input_shape, dim,
                                          keepdim);
        }
    } // namespace autograd::detail

    Tensor amax(const Tensor& input)
    {
        std::vector<std::ptrdiff_t> all_dims(input.ndim());
        std::iota(all_dims.begin(), all_dims.end(), std::ptrdiff_t{0});
        return amax(input, all_dims, false);
    }

    Tensor amax(const Tensor& input, std::ptrdiff_t dim, bool keepdim)
    {
        return amax(input, std::vector<std::ptrdiff_t>{dim}, keepdim);
    }

    Tensor amax(const Tensor& input, const std::vector<std::ptrdiff_t>& dims,
                bool keepdim)
    {
        return reduce_extremum<ops::detail::ReduceMax,
                               autograd::detail::AmaxBackward>(
            input, dims, keepdim, ops::detail::ReduceMax{});
    }

    Tensor amin(const Tensor& input)
    {
        std::vector<std::ptrdiff_t> all_dims(input.ndim());
        std::iota(all_dims.begin(), all_dims.end(), std::ptrdiff_t{0});
        return amin(input, all_dims, false);
    }

    Tensor amin(const Tensor& input, std::ptrdiff_t dim, bool keepdim)
    {
        return amin(input, std::vector<std::ptrdiff_t>{dim}, keepdim);
    }

    Tensor amin(const Tensor& input, const std::vector<std::ptrdiff_t>& dims,
                bool keepdim)
    {
        return reduce_extremum<ops::detail::ReduceMin,
                               autograd::detail::AminBackward>(
            input, dims, keepdim, ops::detail::ReduceMin{});
    }

    Tensor max(const Tensor& input)
    {
        return amax(input);
    }

    ExtremumResult max(const Tensor& input, std::ptrdiff_t dim, bool keepdim)
    {
        return reduce_extremum_with_index<ops::detail::ReduceMax,
                                          autograd::detail::MaxDimBackward>(
            input, dim, keepdim, ops::detail::ReduceMax{});
    }

    Tensor min(const Tensor& input)
    {
        return amin(input);
    }

    ExtremumResult min(const Tensor& input, std::ptrdiff_t dim, bool keepdim)
    {
        return reduce_extremum_with_index<ops::detail::ReduceMin,
                                          autograd::detail::MinDimBackward>(
            input, dim, keepdim, ops::detail::ReduceMin{});
    }

    Tensor argmax(const Tensor& input)
    {
        if (input.size() == 0)
            throw std::invalid_argument(
                "Cannot compute extremum of empty reduction");

        if (input.ndim() == 0)
            return Tensor::zeros({}, DType::INT64, input.device());

        NoGrad no_grad;
        return reduce_extremum_with_index<ops::detail::ReduceMax, void, false>(
            flatten(input), 0, false, ops::detail::ReduceMax{});
    }

    Tensor argmax(const Tensor& input, std::ptrdiff_t dim, bool keepdim)
    {
        return reduce_extremum_with_index<ops::detail::ReduceMax, void, false>(
            input, dim, keepdim, ops::detail::ReduceMax{});
    }

    Tensor argmin(const Tensor& input)
    {
        if (input.size() == 0)
            throw std::invalid_argument(
                "Cannot compute extremum of empty reduction");

        if (input.ndim() == 0)
            return Tensor::zeros({}, DType::INT64, input.device());

        NoGrad no_grad;
        return reduce_extremum_with_index<ops::detail::ReduceMin, void, false>(
            flatten(input), 0, false, ops::detail::ReduceMin{});
    }

    Tensor argmin(const Tensor& input, std::ptrdiff_t dim, bool keepdim)
    {
        return reduce_extremum_with_index<ops::detail::ReduceMin, void, false>(
            input, dim, keepdim, ops::detail::ReduceMin{});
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

    Tensor Tensor::amax() const
    {
        return lighter::amax(*this);
    }

    Tensor Tensor::amax(std::ptrdiff_t dim, bool keepdim) const
    {
        return lighter::amax(*this, dim, keepdim);
    }

    Tensor Tensor::amax(const std::vector<std::ptrdiff_t>& dims,
                        bool keepdim) const
    {
        return lighter::amax(*this, dims, keepdim);
    }

    Tensor Tensor::amin() const
    {
        return lighter::amin(*this);
    }

    Tensor Tensor::amin(std::ptrdiff_t dim, bool keepdim) const
    {
        return lighter::amin(*this, dim, keepdim);
    }

    Tensor Tensor::amin(const std::vector<std::ptrdiff_t>& dims,
                        bool keepdim) const
    {
        return lighter::amin(*this, dims, keepdim);
    }

    Tensor Tensor::max() const
    {
        return lighter::max(*this);
    }

    ExtremumResult Tensor::max(std::ptrdiff_t dim, bool keepdim) const
    {
        return lighter::max(*this, dim, keepdim);
    }

    Tensor Tensor::min() const
    {
        return lighter::min(*this);
    }

    ExtremumResult Tensor::min(std::ptrdiff_t dim, bool keepdim) const
    {
        return lighter::min(*this, dim, keepdim);
    }

    Tensor Tensor::argmax() const
    {
        return lighter::argmax(*this);
    }

    Tensor Tensor::argmax(std::ptrdiff_t dim, bool keepdim) const
    {
        return lighter::argmax(*this, dim, keepdim);
    }

    Tensor Tensor::argmin() const
    {
        return lighter::argmin(*this);
    }

    Tensor Tensor::argmin(std::ptrdiff_t dim, bool keepdim) const
    {
        return lighter::argmin(*this, dim, keepdim);
    }
} // namespace lighter
