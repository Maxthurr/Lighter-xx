#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "operations/detail/binary_elementwise.hpp"
#include "operations/functors/binary_functors.hpp"

#include <format>
#include <lighter/operations/arithmetic.hpp>
#include <stdexcept>

namespace lighter
{
    namespace
    {
        template <typename Op>
        Tensor& binary_inplace(Tensor& self, const Tensor& other,
                               const char* op_name, Op op)
        {
            if (autograd::detail::get_grad_enabled() && self.requires_grad() &&
                self.is_leaf())
                throw std::runtime_error("A leaf tensor that requires "
                                         "gradients cannot be modified in "
                                         "place");

            detail::check_device_dtype(self, other);
            if (!self.is_contiguous())
                throw std::logic_error(std::format(
                    "In-place {} requires a contiguous tensor", op_name));

            auto broadcast = detail::make_broadcast_meta(
                self.shape(), self.strides(), other.shape(), other.strides());
            if (broadcast.output_shape != self.shape())
                throw std::invalid_argument(std::format(
                    "In-place {} output shape does not match tensor shape",
                    op_name));

            detail::binary_elementwise_into(self, other, self, broadcast, op);
            autograd::detail::AutogradTensorAccess::bump_version(self);
            return self;
        }
    } // namespace

    Tensor& Tensor::operator+=(const Tensor& other)
    {
        return binary_inplace(*this, other, "addition", ops::detail::Add{});
    }

    Tensor& Tensor::operator-=(const Tensor& other)
    {
        return binary_inplace(*this, other, "subtraction", ops::detail::Sub{});
    }

    Tensor& Tensor::operator*=(const Tensor& other)
    {
        return binary_inplace(*this, other, "multiplication",
                              ops::detail::Mul{});
    }

    Tensor& Tensor::operator/=(const Tensor& other)
    {
        return binary_inplace(*this, other, "division", ops::detail::Div{});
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
