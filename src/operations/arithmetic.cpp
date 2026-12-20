#include "core/broadcast/broadcast.hpp"
#include "core/offset_calculator/offset_calculator.hpp"
#include "operations/detail/pre_op.hpp"

#include <cstddef>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <stdexcept>

#if defined(LIGHTER_ENABLE_CUDA)
// #include "backends/cuda/operations/arithmetic.cuh"
#endif

namespace lighter
{
    Tensor add(const Tensor& lhs, const Tensor& rhs)
    {
        detail::check_device_dtype(lhs, rhs);

        auto broadcast = detail::make_broadcast_meta(
            lhs.shape(), lhs.strides(), rhs.shape(), rhs.strides());
        Tensor result =
            Tensor::empty(broadcast.output_shape, lhs.dtype(), lhs.device());

        if (result.size() == 0)
            return result;

        detail::OffsetCalculator<3> offset_calculator(
            broadcast.output_shape,
            {result.strides(), broadcast.lhs_strides, broadcast.rhs_strides},
            {result.storage_offset(), lhs.storage_offset(),
             rhs.storage_offset()});

        dtype::dispatch(result.dtype(), [&]<typename T>() {
            if (result.device() == Device::CPU)
                (void)result;
            else if (result.device() == Device::CUDA)
            {
#if defined(LIGHTER_ENABLE_CUDA)
                (void)result;
#else
                throw std::logic_error("CUDA is not enabled");
#endif
            }
        });

        return result;
    }

    Tensor sub(const Tensor& lhs, const Tensor& rhs)
    {
        detail::check_device_dtype(lhs, rhs);
        detail::check_same_shape(lhs, rhs);
        throw std::logic_error("Not implemented yet.");
    }
    Tensor mul(const Tensor& lhs, const Tensor& rhs)
    {
        detail::check_device_dtype(lhs, rhs);
        detail::check_same_shape(lhs, rhs);
        throw std::logic_error("Not implemented yet.");
    }
    Tensor div(const Tensor& lhs, const Tensor& rhs)
    {
        detail::check_device_dtype(lhs, rhs);
        detail::check_same_shape(lhs, rhs);
        throw std::logic_error("Not implemented yet.");
    }
} // namespace lighter
