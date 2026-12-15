#include "backends/cpu/operations/arithmetic.hpp"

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
        check_same_shape(lhs, rhs);

        Tensor result = Tensor::empty_like(lhs);
        // TODO Broadcast the shaped if the tensors are contiguous

        dtype::dispatch(result.dtype(), [&]<typename T>() {
            if (result.device() == Device::CPU)
                lighter::cpu::add(lhs, rhs); // Should probably be changed?
            else if (result.device() == Device::CUDA)
            {
#if defined(LIGHTER_ENABLE_CUDA)
                // TODO An OffsetCalculator and a device-compatible
                // TODO TensorMetadata should be done
                lighter::cuda::add(lhs, rhs);
#else
                throw std::logic_error("CUDA is not enabled");
#endif
            }

            return result;
        });

        throw std::logic_error("Not implemented yet.");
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
