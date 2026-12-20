#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "operations/detail/binary_elementwise.hpp"
#include "operations/functors/binary_functors.hpp"

#include <lighter/operations/arithmetic.hpp>
#include <stdexcept>

namespace lighter
{
    Tensor& Tensor::operator+=(const Tensor& other)
    {
        if (autograd::detail::get_grad_enabled() && requires_grad() &&
            is_leaf())
            throw std::runtime_error(
                "A leaf tensor that requires gradients cannot be modified in "
                "place");

        detail::check_device_dtype(*this, other);
        if (!is_contiguous())
            throw std::logic_error(
                "In-place addition requires a contiguous tensor");

        auto broadcast = detail::make_broadcast_meta(
            shape(), strides(), other.shape(), other.strides());
        if (broadcast.output_shape != shape())
            throw std::invalid_argument(
                "In-place addition output shape does not match tensor shape");

        detail::binary_elementwise_into(*this, other, *this, broadcast,
                                        ops::detail::Add{});
        autograd::detail::AutogradTensorAccess::bump_version(*this);
        return *this;
    }

    Tensor add(const Tensor& lhs, const Tensor& rhs)
    {
        return detail::binary_elementwise(lhs, rhs, ops::detail::Add{});
    }

    Tensor sub(const Tensor& lhs, const Tensor& rhs)
    {
        return detail::binary_elementwise(lhs, rhs, ops::detail::Sub{});
    }
    Tensor mul(const Tensor& lhs, const Tensor& rhs)
    {
        return detail::binary_elementwise(lhs, rhs, ops::detail::Mul{});
    }
    Tensor div(const Tensor& lhs, const Tensor& rhs)
    {
        return detail::binary_elementwise(lhs, rhs, ops::detail::Div{});
    }
} // namespace lighter
