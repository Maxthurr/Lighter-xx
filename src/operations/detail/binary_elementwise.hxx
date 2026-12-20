#pragma once

#include "backends/cpu/operations/binary_elementwise.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/binary_elementwise.cuh"
#endif

#include "core/broadcast/broadcast.hpp"
#include "core/offset_calculator/offset_calculator.hpp"
#include "operations/detail/pre_op.hpp"

#include <stdexcept>

namespace lighter::detail
{
    template <typename Op>
    Tensor binary_elementwise(const Tensor& lhs, const Tensor& rhs, Op op)
    {
        check_device_dtype(lhs, rhs);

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
                lighter::cpu::binary_elementwise<T>(
                    static_cast<const T*>(lhs.data()),
                    static_cast<const T*>(rhs.data()),
                    static_cast<T*>(result.data()), offset_calculator,
                    result.size(), op);
            else if (result.device() == Device::CUDA)
            {
#if defined(LIGHTER_ENABLE_CUDA)
                lighter::cuda::binary_elementwise<T>(
                    static_cast<const T*>(lhs.data()),
                    static_cast<const T*>(rhs.data()),
                    static_cast<T*>(result.data()), offset_calculator,
                    result.size(), op);
#else
                throw std::logic_error("CUDA is not enabled");
#endif
            }
        });

        return result;
    }
} // namespace lighter::detail
