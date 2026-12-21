#include "backends/cpu/operations/reduction.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/reduction.cuh"
#endif

#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/reductions.hpp>
#include <numeric>
#include <stdexcept>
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
    } // namespace

    Tensor sum(const Tensor& input)
    {
        if (input.ndim() == 0)
            return input.copy();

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
            return input.copy();

        const auto& in_shape = input.shape();
        const auto& in_strides = input.strides();
        const std::size_t ndim = input.ndim();
        const std::vector<bool> is_reduced = normalize_reduce_dims(ndim, dims);

        std::vector<std::size_t> out_shape;
        std::vector<std::size_t> kept_shape;
        std::vector<std::ptrdiff_t> kept_in_strides;
        std::vector<std::size_t> reduce_shape;
        std::vector<std::ptrdiff_t> reduce_in_strides;

        std::size_t reduce_numel = 1;
        // Determine which dimensions to reduce
        for (std::size_t i = 0; i < ndim; ++i)
        {
            if (is_reduced[i])
            {
                if (keepdim)
                    out_shape.push_back(1);
                reduce_shape.push_back(in_shape[i]);
                reduce_in_strides.push_back(in_strides[i]);
                reduce_numel *= in_shape[i];
            }
            else
            {
                out_shape.push_back(in_shape[i]);
                kept_shape.push_back(in_shape[i]);
                kept_in_strides.push_back(in_strides[i]);
            }
        }

        Tensor output = Tensor::zeros(out_shape, input.dtype(), input.device());
        if (input.size() == 0 || output.size() == 0)
            return output;

        std::vector<std::ptrdiff_t> out_in_strides(ndim, 0);
        std::vector<std::ptrdiff_t> kept_out_strides;
        kept_out_strides.reserve(kept_shape.size());
        std::size_t out_axis = 0;
        // Map kept dimensions to output strides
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
            in_shape, {out_in_strides, in_strides},
            {output.storage_offset(), input.storage_offset()});
        detail::OffsetCalculator<2> out_offset_calc(
            kept_shape, {kept_out_strides, kept_in_strides},
            {output.storage_offset(), input.storage_offset()});
        detail::OffsetCalculator<1> reduce_offset_calc(
            reduce_shape, {reduce_in_strides}, {0});

        dtype::dispatch(output.dtype(), [&]<typename T>() {
            if (output.device() == Device::CPU)
                cpu::sum<T>(static_cast<const T*>(input.data()),
                            static_cast<T*>(output.data()), in_offset_calc,
                            out_offset_calc, reduce_offset_calc, input.size(),
                            output.size(), reduce_numel);
            else if (output.device() == Device::CUDA)
            {
#if defined(LIGHTER_ENABLE_CUDA)
                cuda::sum<T>(static_cast<const T*>(input.data()),
                             static_cast<T*>(output.data()), in_offset_calc,
                             out_offset_calc, reduce_offset_calc, input.size(),
                             output.size(), reduce_numel);
#else
                throw std::logic_error("CUDA is not enabled");
#endif
            }
        });

        return output;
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

        Tensor result = sum(input, reduce_dims, true);

        // Remove leading dimensions
        for (std::size_t i = 0; i < leading_dims; ++i)
            result = result.squeeze(0);

        return result;
    }
} // namespace lighter
