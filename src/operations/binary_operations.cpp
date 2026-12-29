#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "autograd/nodes/binary.hpp"
#include "operations/detail/add_into_view.hpp"
#include "operations/detail/binary_elementwise.hpp"
#include "operations/functors/binary_functors.hpp"

#include <format>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/comparison.hpp>
#include <lighter/operations/transfer.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace lighter
{
    namespace
    {
        template <typename MakeNode>
        void attach_binary_grad_fn(Tensor& result, const Tensor& lhs,
                                   const Tensor& rhs, MakeNode make_node)
        {
            if (!autograd::detail::get_grad_enabled() ||
                (!lhs.requires_grad() && !rhs.requires_grad()))
                return;

            auto grad_fn = make_node();
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(lhs));
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(rhs));

            const Tensor& tracked_input = lhs.requires_grad() ? lhs : rhs;
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                result, tracked_input, false, std::move(grad_fn));
        }

        template <typename Fn>
        Tensor with_promoted_binary(const Tensor& lhs, const Tensor& rhs,
                                    DType target_dtype, Fn&& fn)
        {
            std::optional<Tensor> lhs_cast;
            std::optional<Tensor> rhs_cast;
            if (lhs.dtype() != target_dtype)
                lhs_cast.emplace(lhs.to(target_dtype));
            if (rhs.dtype() != target_dtype)
                rhs_cast.emplace(rhs.to(target_dtype));

            const Tensor& lhs_p = lhs_cast ? *lhs_cast : lhs;
            const Tensor& rhs_p = rhs_cast ? *rhs_cast : rhs;
            return std::forward<Fn>(fn)(lhs_p, rhs_p);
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

        template <typename Op>
        Tensor& binary_inplace(Tensor& self, const Tensor& other,
                               const char* op_name, Op op)
        {
            if (autograd::detail::get_grad_enabled() && self.requires_grad() &&
                self.is_leaf())
                throw std::runtime_error("A leaf tensor that requires "
                                         "gradients cannot be modified in "
                                         "place");

            detail::check_device(self, other);
            if (!self.is_contiguous())
                throw std::logic_error(std::format(
                    "In-place {} requires a contiguous tensor", op_name));

            std::optional<Tensor> cast_rhs;
            if (other.dtype() != self.dtype())
            {
                if (!dtype::is_safe_cast(other.dtype(), self.dtype()))
                    throw std::invalid_argument(std::format(
                        "In-place {} cannot safely cast '{}' to '{}'", op_name,
                        dtype::name(other.dtype()), dtype::name(self.dtype())));
                NoGrad guard;
                cast_rhs.emplace(other.to(self.dtype()));
            }
            const Tensor& rhs = cast_rhs ? *cast_rhs : other;

            auto broadcast = detail::make_broadcast_meta(
                self.shape(), self.strides(), rhs.shape(), rhs.strides());
            if (broadcast.output_shape != self.shape())
                throw std::invalid_argument(std::format(
                    "In-place {} output shape does not match tensor shape",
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

    Tensor& Tensor::operator+=(double other)
    {
        return *this += Tensor::full({}, other, dtype(), device());
    }

    Tensor& Tensor::operator-=(const Tensor& other)
    {
        return binary_inplace(*this, other, "subtraction", ops::detail::Sub{});
    }

    Tensor& Tensor::operator-=(double other)
    {
        return *this -= Tensor::full({}, other, dtype(), device());
    }

    Tensor& Tensor::operator*=(const Tensor& other)
    {
        return binary_inplace(*this, other, "multiplication",
                              ops::detail::Mul{});
    }

    Tensor& Tensor::operator*=(double other)
    {
        return *this *= Tensor::full({}, other, dtype(), device());
    }

    Tensor& Tensor::operator/=(const Tensor& other)
    {
        return binary_inplace(*this, other, "division", ops::detail::Div{});
    }

    Tensor& Tensor::operator/=(double other)
    {
        return *this /= Tensor::full({}, other, dtype(), device());
    }

    Tensor add(const Tensor& lhs, const Tensor& rhs)
    {
        const DType target = detail::resolve_common_dtype(lhs, rhs);
        return with_promoted_binary(
            lhs, rhs, target, [](const Tensor& lhs_p, const Tensor& rhs_p) {
                Tensor result = detail::binary_elementwise(lhs_p, rhs_p,
                                                           ops::detail::Add{});
                attach_binary_grad_fn(result, lhs_p, rhs_p, [&] {
                    return std::make_shared<autograd::detail::AddBackward>(
                        lhs_p.shape(), rhs_p.shape());
                });
                return result;
            });
    }

    Tensor add(const Tensor& lhs, double rhs)
    {
        if (rhs == 0.0)
            return lhs.copy();
        return add(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor add(double lhs, const Tensor& rhs)
    {
        if (lhs == 0.0)
            return rhs.copy();
        return add(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor sub(const Tensor& lhs, const Tensor& rhs)
    {
        const DType target = detail::resolve_common_dtype(lhs, rhs);
        return with_promoted_binary(
            lhs, rhs, target, [](const Tensor& lhs_p, const Tensor& rhs_p) {
                Tensor result = detail::binary_elementwise(lhs_p, rhs_p,
                                                           ops::detail::Sub{});
                attach_binary_grad_fn(result, lhs_p, rhs_p, [&] {
                    return std::make_shared<autograd::detail::SubBackward>(
                        lhs_p.shape(), rhs_p.shape());
                });
                return result;
            });
    }

    Tensor sub(const Tensor& lhs, double rhs)
    {
        if (rhs == 0.0)
            return lhs.copy();
        return sub(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor sub(double lhs, const Tensor& rhs)
    {
        if (lhs == 0.0)
            return neg(rhs);
        return sub(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor mul(const Tensor& lhs, const Tensor& rhs)
    {
        const DType target = detail::resolve_common_dtype(lhs, rhs);
        return with_promoted_binary(
            lhs, rhs, target, [](const Tensor& lhs_p, const Tensor& rhs_p) {
                Tensor result = detail::binary_elementwise(lhs_p, rhs_p,
                                                           ops::detail::Mul{});
                attach_binary_grad_fn(result, lhs_p, rhs_p, [&] {
                    return std::make_shared<autograd::detail::MulBackward>(
                        lhs_p, rhs_p);
                });
                return result;
            });
    }

    Tensor mul(const Tensor& lhs, double rhs)
    {
        if (rhs == 1.0)
            return lhs.copy();
        if (rhs == -1.0)
            return neg(lhs);
        return mul(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor mul(double lhs, const Tensor& rhs)
    {
        if (lhs == 1.0)
            return rhs.copy();
        if (lhs == -1.0)
            return neg(rhs);
        return mul(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor div(const Tensor& lhs, const Tensor& rhs)
    {
        const DType target = dtype::detail::float_result_type(
            detail::resolve_common_dtype(lhs, rhs));
        return with_promoted_binary(
            lhs, rhs, target, [](const Tensor& lhs_p, const Tensor& rhs_p) {
                Tensor result = detail::binary_elementwise(lhs_p, rhs_p,
                                                           ops::detail::Div{});
                attach_binary_grad_fn(result, lhs_p, rhs_p, [&] {
                    return std::make_shared<autograd::detail::DivBackward>(
                        lhs_p, rhs_p);
                });
                return result;
            });
    }
    Tensor div(const Tensor& lhs, double rhs)
    {
        // TODO Promote integer/bool inputs to float for +/-1.0 and
        // TODO non-integer scalar values once the Scalar type replaces double.
        if (rhs == 1.0)
            return lhs.copy();
        if (rhs == -1.0)
            return neg(lhs);
        return div(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor div(double lhs, const Tensor& rhs)
    {
        return div(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor pow(const Tensor& lhs, const Tensor& rhs)
    {
        const DType target = detail::resolve_common_dtype(lhs, rhs);
        return with_promoted_binary(
            lhs, rhs, target, [](const Tensor& lhs_p, const Tensor& rhs_p) {
                Tensor result = detail::binary_elementwise(lhs_p, rhs_p,
                                                           ops::detail::Pow{});
                attach_binary_grad_fn(result, lhs_p, rhs_p, [&] {
                    return std::make_shared<autograd::detail::PowBackward>(
                        lhs_p, rhs_p, result);
                });
                return result;
            });
    }
    Tensor pow(const Tensor& lhs, double rhs)
    {
        if (rhs == 0.0)
            return Tensor::ones_like(lhs);
        if (rhs == 1.0)
            return lhs.copy();
        if (rhs == -1.0)
            return div(1.0, lhs);
        if (rhs == 2.0)
            return mul(lhs, lhs);
        if (rhs == 0.5)
            return sqrt(lhs);
        if (rhs == -0.5)
            return div(1.0, sqrt(lhs));
        return pow(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor pow(double lhs, const Tensor& rhs)
    {
        return pow(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor Tensor::pow(const Tensor& exponent) const
    {
        return lighter::pow(*this, exponent);
    }

    Tensor Tensor::pow(double exponent) const
    {
        return lighter::pow(*this, exponent);
    }

    Tensor max(const Tensor& lhs, const Tensor& rhs)
    {
        const DType target = detail::resolve_common_dtype(lhs, rhs);
        return with_promoted_binary(
            lhs, rhs, target, [](const Tensor& lhs_p, const Tensor& rhs_p) {
                Tensor result = detail::binary_elementwise(lhs_p, rhs_p,
                                                           ops::detail::Max{});
                attach_binary_grad_fn(result, lhs_p, rhs_p, [&] {
                    return std::make_shared<autograd::detail::MaxBackward>(
                        lhs_p, rhs_p);
                });
                return result;
            });
    }

    Tensor max(const Tensor& lhs, double rhs)
    {
        return max(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor max(double lhs, const Tensor& rhs)
    {
        return max(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor min(const Tensor& lhs, const Tensor& rhs)
    {
        const DType target = detail::resolve_common_dtype(lhs, rhs);
        return with_promoted_binary(
            lhs, rhs, target, [](const Tensor& lhs_p, const Tensor& rhs_p) {
                Tensor result = detail::binary_elementwise(lhs_p, rhs_p,
                                                           ops::detail::Min{});
                attach_binary_grad_fn(result, lhs_p, rhs_p, [&] {
                    return std::make_shared<autograd::detail::MinBackward>(
                        lhs_p, rhs_p);
                });
                return result;
            });
    }

    Tensor min(const Tensor& lhs, double rhs)
    {
        return min(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor min(double lhs, const Tensor& rhs)
    {
        return min(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor eq(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Eq{});
    }

    Tensor eq(const Tensor& lhs, double rhs)
    {
        return eq(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor eq(double lhs, const Tensor& rhs)
    {
        return eq(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor ne(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Ne{});
    }

    Tensor ne(const Tensor& lhs, double rhs)
    {
        return ne(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor ne(double lhs, const Tensor& rhs)
    {
        return ne(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor lt(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Lt{});
    }

    Tensor lt(const Tensor& lhs, double rhs)
    {
        return lt(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor lt(double lhs, const Tensor& rhs)
    {
        return lt(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor le(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Le{});
    }

    Tensor le(const Tensor& lhs, double rhs)
    {
        return le(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor le(double lhs, const Tensor& rhs)
    {
        return le(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor gt(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Gt{});
    }

    Tensor gt(const Tensor& lhs, double rhs)
    {
        return gt(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor gt(double lhs, const Tensor& rhs)
    {
        return gt(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

    Tensor ge(const Tensor& lhs, const Tensor& rhs)
    {
        return binary_comparison(lhs, rhs, ops::detail::Ge{});
    }

    Tensor ge(const Tensor& lhs, double rhs)
    {
        return ge(lhs, Tensor::full({}, rhs, lhs.dtype(), lhs.device()));
    }

    Tensor ge(double lhs, const Tensor& rhs)
    {
        return ge(Tensor::full({}, lhs, rhs.dtype(), rhs.device()), rhs);
    }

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
