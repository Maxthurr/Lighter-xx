#include "backends/cpu/operations/arithmetic.hpp"

#include "core/broadcast/broadcast.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <stdexcept>
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/arithmetic.cuh"
#endif

namespace lighter
{
    namespace
    {
        void check_device_dtype(const Tensor& lhs, const Tensor& rhs)
        {
            if (lhs.device() != rhs.device())
                throw std::invalid_argument(
                    "Input Tensors are not on the same device");
            if (lhs.dtype() != rhs.dtype())
                throw std::invalid_argument(
                    "Input Tensors do not share the same dtype");
        }

        void check_same_shape(const Tensor& lhs, const Tensor& rhs)
        {
            const auto& lhs_shape = lhs.shape();
            const auto& rhs_shape = rhs.shape();
            if (lhs_shape.size() != rhs_shape.size())
                throw std::invalid_argument(
                    "Input Tensors do have the same shape");

            for (std::size_t i = 0; i < lhs_shape.size(); ++i)
            {
                if (lhs_shape[i] != rhs_shape[i])
                    throw std::invalid_argument(
                        "Input Tensors do have the same shape");
            }
        }
    } // namespace

    Tensor add(const Tensor& lhs, const Tensor& rhs)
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
                // TODO Change to templated function taking data pointers and
                // TODO OffsetCalculator
                lighter::cpu::add(lhs, rhs); // Should probably be changed?
            else if (result.device() == Device::CUDA)
            {
#if defined(LIGHTER_ENABLE_CUDA)
                lighter::cuda::add(lhs, rhs);
#else
                throw std::logic_error("CUDA is not enabled");
#endif
            }
        });

        return result;
    }

    Tensor sub(const Tensor& lhs, const Tensor& rhs)
    {
        check_device_dtype(lhs, rhs);
        check_same_shape(lhs, rhs);
        throw std::logic_error("Not implemented yet.");
    }
    Tensor mul(const Tensor& lhs, const Tensor& rhs)
    {
        check_device_dtype(lhs, rhs);
        check_same_shape(lhs, rhs);
        throw std::logic_error("Not implemented yet.");
    }
    Tensor div(const Tensor& lhs, const Tensor& rhs)
    {
        check_device_dtype(lhs, rhs);
        check_same_shape(lhs, rhs);
        throw std::logic_error("Not implemented yet.");
    }
} // namespace lighter
