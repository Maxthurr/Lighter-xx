#pragma once

#include "backends/cpu/operations/binary_elementwise.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/binary_elementwise.cuh"
#endif

#include "core/broadcast/broadcast.hpp"
#include "core/offset_calculator/offset_calculator.hpp"
#include "operations/detail/pre_op.hpp"

#include <stdexcept>
#include <type_traits>

namespace lighter::detail
{
    template <typename Op, typename OutT = void>
    void binary_elementwise_into(const Tensor& lhs, const Tensor& rhs,
                                 Tensor& result,
                                 const BroadcastMetadata& broadcast, Op op)
    {
        if (result.size() == 0)
            return;

        detail::OffsetCalculator<3> offset_calculator(
            broadcast.output_shape,
            {result.strides(), broadcast.lhs_strides, broadcast.rhs_strides},
            {result.storage_offset(), lhs.storage_offset(),
             rhs.storage_offset()});

        dtype::dispatch(lhs.dtype(), [&]<typename T>() {
            using ResultT = std::conditional_t<std::is_void_v<OutT>, T, OutT>;
            if (result.device() == Device::CPU)
                lighter::cpu::binary_elementwise<T, Op, ResultT>(
                    static_cast<const T*>(lhs.data()),
                    static_cast<const T*>(rhs.data()),
                    static_cast<ResultT*>(result.data()), offset_calculator,
                    result.size(), op);
            else if (result.device() == Device::CUDA)
            {
#if defined(LIGHTER_ENABLE_CUDA)
                lighter::cuda::binary_elementwise<T, Op, ResultT>(
                    static_cast<const T*>(lhs.data()),
                    static_cast<const T*>(rhs.data()),
                    static_cast<ResultT*>(result.data()), offset_calculator,
                    result.size(), op);
#else
                throw std::logic_error("CUDA is not enabled");
#endif
            }
        });
    }

    template <typename Op, typename OutT>
    Tensor binary_elementwise(const Tensor& lhs, const Tensor& rhs, Op op)
    {
        check_device_dtype(lhs, rhs);

        auto broadcast = detail::make_broadcast_meta(
            lhs.shape(), lhs.strides(), rhs.shape(), rhs.strides());
        DType out_dtype = lhs.dtype();
        if constexpr (!std::is_void_v<OutT>)
            out_dtype = dtype::dtype_of_v<OutT>;

        Tensor result =
            Tensor::empty(broadcast.output_shape, out_dtype, lhs.device());

        binary_elementwise_into<Op, OutT>(lhs, rhs, result, broadcast, op);

        return result;
    }
} // namespace lighter::detail
