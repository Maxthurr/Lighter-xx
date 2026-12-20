#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <stdexcept>

namespace lighter::detail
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
            throw std::invalid_argument("Input Tensors do have the same shape");

        for (std::size_t i = 0; i < lhs_shape.size(); ++i)
        {
            if (lhs_shape[i] != rhs_shape[i])
                throw std::invalid_argument(
                    "Input Tensors do have the same shape");
        }
    }
} // namespace lighter::detail
