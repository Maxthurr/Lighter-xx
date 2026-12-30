#pragma once

#include "backends/cpu/operations/unary_elementwise.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/unary_elementwise.cuh"
#endif

#include "core/offset_calculator/offset_calculator.hpp"

#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>

namespace lighter::detail
{
    template <typename Op, bool FloatOnly>
    void unary_elementwise_into(const Tensor& input, Tensor& result, Op op)
    {
        if (result.size() == 0)
            return;

        detail::OffsetCalculator<2> offset_calculator(
            result.shape(), {result.strides(), input.strides()},
            {result.storage_offset(), input.storage_offset()});

        auto launch = [&]<typename T>() {
            if (result.device() == Device::CPU)
                lighter::cpu::unary_elementwise<T>(
                    static_cast<const T*>(input.data()),
                    static_cast<T*>(result.data()), offset_calculator,
                    result.size(), op);
            else if (result.device() == Device::CUDA)
            {
#if defined(LIGHTER_ENABLE_CUDA)
                lighter::cuda::unary_elementwise<T>(
                    static_cast<const T*>(input.data()),
                    static_cast<T*>(result.data()), offset_calculator,
                    result.size(), op);
#else
                throw std::logic_error(
                    "unary_elementwise: CUDA is not enabled");
#endif
            }
        };

        if constexpr (FloatOnly)
            dtype::dispatch_floating(result.dtype(), launch);
        else
            dtype::dispatch(result.dtype(), launch);
    }

    template <typename Op, bool FloatOnly>
    Tensor unary_elementwise(const Tensor& input, Op op)
    {
        Tensor result =
            Tensor::empty(input.shape(), input.dtype(), input.device());
        unary_elementwise_into<Op, FloatOnly>(input, result, op);
        return result;
    }
} // namespace lighter::detail
