#include "autograd/nodes/binary.hpp"
#include "operations/detail/add_into_view.hpp"
#include "operations/detail/binary_elementwise.hpp"
#include "operations/functors/binary_functors.hpp"
#include "operations/utils.hpp"

#include <format>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/comparison.hpp>
#include <lighter/operations/transfer.hpp>
#include <memory>
#include <optional>
#include <stdexcept>

#define LIGHTER_DEFINE_SCALAR_OVERLOADS(name)                                  \
    Tensor name(const Tensor& lhs, Scalar rhs)                                 \
    {                                                                          \
        return name(lhs, make_scalar_tensor(rhs, lhs));                        \
    }                                                                          \
    Tensor name(Scalar lhs, const Tensor& rhs)                                 \
    {                                                                          \
        return name(make_scalar_tensor(lhs, rhs), rhs);                        \
    }

namespace lighter
{
    namespace
    {
        using ops::detail::attach_binary_grad_fn;
        using ops::detail::with_promoted_binary;

        template <typename Op, bool PromoteToFloat = false, typename MakeNode>
        Tensor binary_op(const Tensor& lhs, const Tensor& rhs, Op op,
                         MakeNode&& make_node)
        {
            const DType common = detail::resolve_common_dtype(lhs, rhs);
            const DType target = PromoteToFloat ?
                                     dtype::detail::float_result_type(common) :
                                     common;
            return with_promoted_binary(
                lhs, rhs, target,
                [&](const Tensor& lhs_p, const Tensor& rhs_p) {
                    Tensor result =
                        detail::binary_elementwise(lhs_p, rhs_p, op);
                    attach_binary_grad_fn(result, lhs_p, rhs_p, [&] {
                        return make_node(lhs_p, rhs_p, result);
                    });
                    return result;
                });
        }

        template <typename Op>
        Tensor binary_comparison(const Tensor& lhs, const Tensor& rhs, Op op)
        {
            const DType target = detail::resolve_common_dtype(lhs, rhs);
            if (lhs.dtype() == target && rhs.dtype() == target)
                return detail::binary_elementwise<Op, bool>(lhs, rhs, op);

            NoGrad guard;
            return with_promoted_binary(
                lhs, rhs, target, [&](const Tensor& l, const Tensor& r) {
                    return detail::binary_elementwise<Op, bool>(l, r, op);
                });
        }

        DType float_scalar_target(const Tensor& ref, Scalar value)
        {
            return dtype::detail::float_result_type(
                dtype::promote_type_with_scalar(ref.dtype(), value.dtype()));
        }

        Tensor make_scalar_tensor(Scalar value, const Tensor& ref)
        {
            const DType target =
                dtype::promote_type_with_scalar(ref.dtype(), value.dtype());
            return Tensor::full({}, value, target, ref.device());
        }

        template <typename Op>
        Tensor& binary_inplace(Tensor& self, const Tensor& other,
                               const char* op_name, Op op)
        {
            if (autograd::detail::get_grad_enabled() && self.requires_grad() &&
                self.is_leaf())
                throw std::runtime_error(std::format(
                    "In-place {}: a leaf tensor that requires gradients cannot "
                    "be modified in place",
                    op_name));

            detail::check_device(self, other);
            if (!self.is_contiguous())
                throw std::logic_error(std::format(
                    "In-place {}: requires a contiguous tensor", op_name));

            std::optional<Tensor> cast_rhs;
            if (other.dtype() != self.dtype())
            {
                if (!dtype::is_safe_cast(other.dtype(), self.dtype()))
                    throw std::invalid_argument(std::format(
                        "In-place {}: cannot safely cast '{}' to '{}'", op_name,
                        dtype::name(other.dtype()), dtype::name(self.dtype())));
                NoGrad guard;
                cast_rhs.emplace(other.to(self.dtype()));
            }
            const Tensor& rhs = cast_rhs ? *cast_rhs : other;

            auto broadcast = detail::make_broadcast_meta(
                self.shape(), self.strides(), rhs.shape(), rhs.strides());
            if (broadcast.output_shape != self.shape())
                throw std::invalid_argument(std::format(
                    "In-place {}: output shape does not match tensor shape",
                    op_name));

            detail::binary_elementwise_into(self, rhs, self, broadcast, op);
            autograd::detail::AutogradTensorAccess::bump_version(self);
            return self;
        }
    } // namespace

    Tensor& Tensor::operator+=(const Tensor& other)
    {
        return binary_inplace(*this, other, "addition", ops::detail::Add{});
    }

    Tensor& Tensor::operator+=(Scalar other)
    {
        return *this += Tensor::full({}, other, dtype(), device());
    }

    Tensor& Tensor::operator-=(const Tensor& other)
    {
        return binary_inplace(*this, other, "subtraction", ops::detail::Sub{});
    }

    Tensor& Tensor::operator-=(Scalar other)
    {
        return *this -= Tensor::full({}, other, dtype(), device());
    }

    Tensor& Tensor::operator*=(const Tensor& other)
    {
        return binary_inplace(*this, other, "multiplication",
                              ops::detail::Mul{});
    }

    Tensor& Tensor::operator*=(Scalar other)
    {
        return *this *= Tensor::full({}, other, dtype(), device());
    }

    Tensor& Tensor::operator/=(const Tensor& other)
    {
        return binary_inplace(*this, other, "division", ops::detail::Div{});
    }

    Tensor& Tensor::operator/=(Scalar other)
    {
        return *this /= Tensor::full({}, other, dtype(), device());
    }

    Tensor add(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_op(
            lhs, rhs, ops::detail::Add{},
            [](const Tensor& l, const Tensor& r, const Tensor&) {
                return std::make_shared<autograd::detail::AddBackward>(
                    l.shape(), r.shape());
            });
    }

    Tensor add(const Tensor& lhs, Scalar rhs)
    {
        const DType target =
            dtype::promote_type_with_scalar(lhs.dtype(), rhs.dtype());
        if (rhs.is_equal(0.0) && target == lhs.dtype())
            return lhs.copy();
        return add(lhs, Tensor::full({}, rhs, target, lhs.device()));
    }

    Tensor add(Scalar lhs, const Tensor& rhs)
    {
        const DType target =
            dtype::promote_type_with_scalar(rhs.dtype(), lhs.dtype());
        if (lhs.is_equal(0.0) && target == rhs.dtype())
            return rhs.copy();
        return add(Tensor::full({}, lhs, target, rhs.device()), rhs);
    }

    Tensor sub(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_op(
            lhs, rhs, ops::detail::Sub{},
            [](const Tensor& l, const Tensor& r, const Tensor&) {
                return std::make_shared<autograd::detail::SubBackward>(
                    l.shape(), r.shape());
            });
    }

    Tensor sub(const Tensor& lhs, Scalar rhs)
    {
        const DType target =
            dtype::promote_type_with_scalar(lhs.dtype(), rhs.dtype());
        if (rhs.is_equal(0.0) && target == lhs.dtype())
            return lhs.copy();
        return sub(lhs, Tensor::full({}, rhs, target, lhs.device()));
    }

    Tensor sub(Scalar lhs, const Tensor& rhs)
    {
        const DType target =
            dtype::promote_type_with_scalar(rhs.dtype(), lhs.dtype());
        if (lhs.is_equal(0.0) && target == rhs.dtype())
            return neg(rhs);
        return sub(Tensor::full({}, lhs, target, rhs.device()), rhs);
    }

    Tensor mul(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_op(
            lhs, rhs, ops::detail::Mul{},
            [](const Tensor& l, const Tensor& r, const Tensor&) {
                return std::make_shared<autograd::detail::MulBackward>(l, r);
            });
    }

    Tensor mul(const Tensor& lhs, Scalar rhs)
    {
        const DType target =
            dtype::promote_type_with_scalar(lhs.dtype(), rhs.dtype());
        if (target == lhs.dtype())
        {
            if (rhs.is_equal(1.0))
                return lhs.copy();
            if (rhs.is_equal(-1.0))
                return neg(lhs);
        }
        return mul(lhs, Tensor::full({}, rhs, target, lhs.device()));
    }

    Tensor mul(Scalar lhs, const Tensor& rhs)
    {
        const DType target =
            dtype::promote_type_with_scalar(rhs.dtype(), lhs.dtype());
        if (target == rhs.dtype())
        {
            if (lhs.is_equal(1.0))
                return rhs.copy();
            if (lhs.is_equal(-1.0))
                return neg(rhs);
        }
        return mul(Tensor::full({}, lhs, target, rhs.device()), rhs);
    }

    Tensor div(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_op<ops::detail::Div, true>(
            lhs, rhs, ops::detail::Div{},
            [](const Tensor& l, const Tensor& r, const Tensor&) {
                return std::make_shared<autograd::detail::DivBackward>(l, r);
            });
    }
    Tensor div(const Tensor& lhs, Scalar rhs)
    {
        const DType target = float_scalar_target(lhs, rhs);
        if (rhs.is_equal(1.0))
            return lhs.dtype() == target ? lhs.copy() : lhs.to(target);
        if (rhs.is_equal(-1.0))
            return neg(lhs.dtype() == target ? lhs : lhs.to(target));
        return div(lhs, Tensor::full({}, rhs, target, lhs.device()));
    }

    Tensor div(Scalar lhs, const Tensor& rhs)
    {
        const DType target = float_scalar_target(rhs, lhs);
        return div(Tensor::full({}, lhs, target, rhs.device()), rhs);
    }

    Tensor pow(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_op(
            lhs, rhs, ops::detail::Pow{},
            [](const Tensor& l, const Tensor& r, const Tensor& result) {
                return std::make_shared<autograd::detail::PowBackward>(l, r,
                                                                       result);
            });
    }
    Tensor pow(const Tensor& lhs, Scalar rhs)
    {
        if (rhs.is_equal(-1.0))
            return div(1.0, lhs);
        if (rhs.is_equal(0.5))
            return sqrt(lhs);
        if (rhs.is_equal(-0.5))
            return div(1.0, sqrt(lhs));

        const DType target =
            dtype::promote_type_with_scalar(lhs.dtype(), rhs.dtype());
        if (target == lhs.dtype())
        {
            if (rhs.is_equal(0.0))
                return Tensor::ones_like(lhs);
            if (rhs.is_equal(1.0))
                return lhs.copy();
            if (rhs.is_equal(2.0))
                return mul(lhs, lhs);
        }
        return pow(lhs, Tensor::full({}, rhs, target, lhs.device()));
    }

    Tensor pow(Scalar lhs, const Tensor& rhs)
    {
        return pow(make_scalar_tensor(lhs, rhs), rhs);
    }

    Tensor Tensor::pow(const Tensor& exponent) const
    {
        return lighter::pow(*this, exponent);
    }

    Tensor Tensor::pow(Scalar exponent) const
    {
        return lighter::pow(*this, exponent);
    }

    Tensor max(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_op(
            lhs, rhs, ops::detail::Max{},
            [](const Tensor& l, const Tensor& r, const Tensor&) {
                return std::make_shared<autograd::detail::MaxBackward>(l, r);
            });
    }
    LIGHTER_DEFINE_SCALAR_OVERLOADS(max)

    Tensor min(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_op(
            lhs, rhs, ops::detail::Min{},
            [](const Tensor& l, const Tensor& r, const Tensor&) {
                return std::make_shared<autograd::detail::MinBackward>(l, r);
            });
    }
    LIGHTER_DEFINE_SCALAR_OVERLOADS(min)

    Tensor eq(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Eq{});
    }
    LIGHTER_DEFINE_SCALAR_OVERLOADS(eq)

    Tensor ne(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Ne{});
    }
    LIGHTER_DEFINE_SCALAR_OVERLOADS(ne)

    Tensor lt(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Lt{});
    }
    LIGHTER_DEFINE_SCALAR_OVERLOADS(lt)

    Tensor le(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Le{});
    }
    LIGHTER_DEFINE_SCALAR_OVERLOADS(le)

    Tensor gt(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Gt{});
    }
    LIGHTER_DEFINE_SCALAR_OVERLOADS(gt)

    Tensor ge(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Ge{});
    }
    LIGHTER_DEFINE_SCALAR_OVERLOADS(ge)

#undef LIGHTER_DEFINE_SCALAR_OVERLOADS

    namespace autograd::detail
    {
        Tensor max_grad_mask(const Tensor& lhs, const Tensor& rhs)
        {
            return lighter::detail::binary_elementwise(
                lhs, rhs, ops::detail::MaxGradMask{});
        }

        Tensor min_grad_mask(const Tensor& lhs, const Tensor& rhs)
        {
            return lighter::detail::binary_elementwise(
                lhs, rhs, ops::detail::MinGradMask{});
        }
    } // namespace autograd::detail

    namespace ops::detail
    {
        void add_into_view(Tensor& dst, const Tensor& src)
        {
            auto broadcast = lighter::detail::make_broadcast_meta(
                dst.shape(), dst.strides(), src.shape(), src.strides());
            lighter::detail::binary_elementwise_into(dst, src, dst, broadcast,
                                                     Add{});
        }
    } // namespace ops::detail
} // namespace lighter
