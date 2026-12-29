#include "autograd/nodes/indexing.hpp"

#include "backends/cpu/operations/indexing.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/indexing.cuh"
#endif
#include "core/offset_calculator/offset_calculator.hpp"
#include "operations/utils.hpp"

#include <cstddef>
#include <cstdint>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/indexing.hpp>
#include <lighter/operations/transfer.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace lighter
{
    namespace
    {
        std::size_t validate_gather(const Tensor& input, std::ptrdiff_t raw_dim,
                                    const Tensor& index)
        {
            if (input.device() != index.device())
                throw std::invalid_argument(
                    "gather inputs must be on the same device");
            if (input.ndim() == 0)
                throw std::invalid_argument("gather requires input rank >= 1");
            if (!dtype::is_integral(index.dtype()))
                throw std::invalid_argument(
                    "gather index must have an integral dtype");

            const std::size_t dim =
                ops::detail::normalize_dim(raw_dim, input.ndim(), "gather");
            if (index.ndim() != input.ndim())
                throw std::invalid_argument(
                    "gather index must have the same rank as input");

            for (std::size_t d = 0; d < input.ndim(); ++d)
            {
                if (d != dim && index.shape()[d] != input.shape()[d])
                    throw std::invalid_argument(
                        "gather index shape must match input shape on all "
                        "dimensions except dim");
            }

            return dim;
        }

        std::vector<std::ptrdiff_t>
        zero_stride_along(const std::vector<std::ptrdiff_t>& strides,
                          std::size_t dim)
        {
            std::vector<std::ptrdiff_t> result = strides;
            result[dim] = 0;
            return result;
        }
    } // namespace

    Tensor gather(const Tensor& input, std::ptrdiff_t raw_dim,
                  const Tensor& index)
    {
        const std::size_t dim = validate_gather(input, raw_dim, index);

        std::optional<Tensor> cast_index;
        if (index.dtype() != DType::INT64)
        {
            NoGrad guard;
            cast_index.emplace(index.to(DType::INT64));
        }
        const Tensor& index_i64 = cast_index ? *cast_index : index;

        Tensor output =
            Tensor::empty(index_i64.shape(), input.dtype(), input.device());
        if (output.size() > 0)
        {
            const std::vector<std::ptrdiff_t> in_strides =
                zero_stride_along(input.strides(), dim);
            const detail::OffsetCalculator<3> offset_calc(
                output.shape(),
                {output.strides(), index_i64.strides(), in_strides},
                {output.storage_offset(), index_i64.storage_offset(),
                 input.storage_offset()});

            const std::ptrdiff_t dim_stride = input.strides()[dim];
            const std::size_t dim_size = input.shape()[dim];

            dtype::dispatch(input.dtype(), [&]<typename T>() {
                if (output.device() == Device::CPU)
                    cpu::gather_forward<T>(
                        static_cast<const T*>(input.data()),
                        static_cast<const std::int64_t*>(index_i64.data()),
                        static_cast<T*>(output.data()), offset_calc, dim_stride,
                        dim_size, output.size());
                else if (output.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::gather_forward<T>(
                        static_cast<const T*>(input.data()),
                        static_cast<const std::int64_t*>(index_i64.data()),
                        static_cast<T*>(output.data()), offset_calc, dim_stride,
                        dim_size, output.size());
#else
                    throw std::logic_error("CUDA is not enabled");
#endif
                }
            });
        }

        ops::detail::attach_unary_grad_fn(output, input, [&] {
            return std::make_shared<autograd::detail::GatherBackward>(
                index_i64, input.shape(), dim);
        });
        return output;
    }

    Tensor one_hot(const Tensor& indices, std::size_t num_classes, DType dtype)
    {
        if (!dtype::is_integral(indices.dtype()))
            throw std::invalid_argument(
                "one_hot requires an integral index tensor");
        if (num_classes == 0)
            throw std::invalid_argument(
                "one_hot requires num_classes to be at least 1");
        if (!dtype::is_supported(dtype))
            throw std::invalid_argument("Unsupported dtype for one_hot");

        std::optional<Tensor> cast_indices;
        if (indices.dtype() != DType::INT64)
        {
            NoGrad guard;
            cast_indices.emplace(indices.to(DType::INT64));
        }
        const Tensor& indices_i64 = cast_indices ? *cast_indices : indices;

        std::vector<std::size_t> out_shape = indices_i64.shape();
        out_shape.push_back(num_classes);

        Tensor output = Tensor::zeros(out_shape, dtype, indices_i64.device());
        if (indices_i64.size() > 0)
        {
            const detail::OffsetCalculator<1> in_calc(
                indices_i64.shape(), {indices_i64.strides()},
                {indices_i64.storage_offset()});

            dtype::dispatch(dtype, [&]<typename T>() {
                if (output.device() == Device::CPU)
                    cpu::one_hot_forward<T>(
                        static_cast<const std::int64_t*>(indices_i64.data()),
                        static_cast<T*>(output.data()), in_calc, num_classes,
                        indices_i64.size());
                else if (output.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::one_hot_forward<T>(
                        static_cast<const std::int64_t*>(indices_i64.data()),
                        static_cast<T*>(output.data()), in_calc, num_classes,
                        indices_i64.size());
#else
                    throw std::logic_error("CUDA is not enabled");
#endif
                }
            });
        }

        return output;
    }

    namespace autograd::detail
    {
        Tensor gather_backward(const Tensor& grad, const Tensor& index,
                               const std::vector<std::size_t>& input_shape,
                               std::size_t dim)
        {
            Tensor grad_input =
                Tensor::zeros(input_shape, grad.dtype(), grad.device());
            if (grad.size() == 0)
                return grad_input;

            const std::vector<std::ptrdiff_t> gi_strides =
                zero_stride_along(grad_input.strides(), dim);
            const lighter::detail::OffsetCalculator<3> offset_calc(
                grad.shape(), {grad.strides(), index.strides(), gi_strides},
                {grad.storage_offset(), index.storage_offset(),
                 grad_input.storage_offset()});

            const std::ptrdiff_t dim_stride = grad_input.strides()[dim];
            const std::size_t dim_size = input_shape[dim];
            const bool unique_indices = index.shape()[dim] == 1;

            dtype::dispatch(grad.dtype(), [&]<typename T>() {
                if (grad_input.device() == Device::CPU)
                    cpu::gather_backward<T>(
                        static_cast<const T*>(grad.data()),
                        static_cast<const std::int64_t*>(index.data()),
                        static_cast<T*>(grad_input.data()), offset_calc,
                        dim_stride, dim_size, grad.size(), unique_indices);
                else if (grad_input.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::gather_backward<T>(
                        static_cast<const T*>(grad.data()),
                        static_cast<const std::int64_t*>(index.data()),
                        static_cast<T*>(grad_input.data()), offset_calc,
                        dim_stride, dim_size, grad.size(), unique_indices);
#else
                    throw std::logic_error("CUDA is not enabled");
#endif
                }
            });

            return grad_input;
        }
    } // namespace autograd::detail
} // namespace lighter
