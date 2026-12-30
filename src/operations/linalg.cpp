#include "autograd/nodes/linalg.hpp"

#include "backends/cpu/operations/matmul.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/matmul.cuh"
#endif
#include "core/broadcast/broadcast.hpp"
#include "core/offset_calculator/offset_calculator.hpp"
#include "memory/strided_copy.hpp"
#include "operations/detail/pre_op.hpp"
#include "operations/utils.hpp"

#include <cstddef>
#include <format>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/linalg.hpp>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace lighter
{
    namespace
    {
        struct MatmulPlan
        {
            std::size_t m;
            std::size_t k;
            std::size_t n;
            std::size_t batch_count;
            BroadcastMetadata batch;
            ShapeType out_shape;
        };

        DType validate_matmul_inputs(const Tensor& lhs, const Tensor& rhs)
        {
            const DType common = detail::resolve_common_dtype(lhs, rhs);
            if (dtype::is_boolean(lhs.dtype()) ||
                dtype::is_boolean(rhs.dtype()))
                throw std::invalid_argument(
                    "matmul: does not support bool tensors");
            if (lhs.ndim() < 2 || rhs.ndim() < 2)
                throw std::invalid_argument(std::format(
                    "matmul: currently requires rank >= 2 (got {}-D and {}-D)",
                    lhs.ndim(), rhs.ndim()));
            return common;
        }

        MatmulPlan make_matmul_plan(const Tensor& lhs, const Tensor& rhs)
        {
            const std::size_t lhs_rank = lhs.ndim();
            const std::size_t rhs_rank = rhs.ndim();
            const std::size_t m = lhs.shape()[lhs_rank - 2];
            const std::size_t k = lhs.shape()[lhs_rank - 1];
            const std::size_t k_rhs = rhs.shape()[rhs_rank - 2];
            const std::size_t n = rhs.shape()[rhs_rank - 1];

            if (k != k_rhs)
                throw std::invalid_argument(
                    std::format("matmul: inner dimensions do not match ({} vs "
                                "{})",
                                k, k_rhs));

            // Broadcast only to the second-to-last dimension
            const ShapeType lhs_batch(lhs.shape().begin(),
                                      lhs.shape().end() - 2);
            const StridesType lhs_batch_strides(lhs.strides().begin(),
                                                lhs.strides().end() - 2);
            const ShapeType rhs_batch(rhs.shape().begin(),
                                      rhs.shape().end() - 2);
            const StridesType rhs_batch_strides(rhs.strides().begin(),
                                                rhs.strides().end() - 2);

            BroadcastMetadata batch = detail::make_broadcast_meta(
                lhs_batch, lhs_batch_strides, rhs_batch, rhs_batch_strides);

            ShapeType out_shape = batch.output_shape;
            out_shape.push_back(m);
            out_shape.push_back(n);

            std::size_t batch_count = 1;
            for (const std::size_t dim : batch.output_shape)
                batch_count *= dim;

            return {
                m, k, n, batch_count, std::move(batch), std::move(out_shape)};
        }

        void dispatch_batched_matmul(const Tensor& lhs, const Tensor& rhs,
                                     Tensor& result, const MatmulPlan& plan)
        {
            if (plan.batch_count == 0)
                return;

            const detail::OffsetCalculator<2> batch_offset_calc(
                plan.batch.output_shape,
                {plan.batch.lhs_strides, plan.batch.rhs_strides},
                {lhs.storage_offset(), rhs.storage_offset()});

            dtype::dispatch(lhs.dtype(), [&]<typename T>() {
                if constexpr (!std::is_same_v<T, bool>)
                {
                    const auto* lhs_base = static_cast<const T*>(lhs.data());
                    const auto* rhs_base = static_cast<const T*>(rhs.data());
                    auto* out_base = static_cast<T*>(result.data());

                    if (lhs.device() == Device::CPU)
                        cpu::matmul_batched<T>(
                            lhs_base, rhs_base, out_base, plan.m, plan.k,
                            plan.n, batch_offset_calc, plan.batch_count);
                    else if (lhs.device() == Device::CUDA)
                    {
#if defined(LIGHTER_ENABLE_CUDA)
                        cuda::matmul_batched<T>(
                            lhs_base, rhs_base, out_base, plan.m, plan.k,
                            plan.n, batch_offset_calc, plan.batch_count);
#else
                        throw std::logic_error("matmul: CUDA is not enabled");
#endif
                    }
                }
            });
        }
    } // namespace

    Tensor matmul(const Tensor& lhs, const Tensor& rhs)
    {
        const DType common = validate_matmul_inputs(lhs, rhs);

        return ops::detail::with_promoted_binary(
            lhs, rhs, common, [](const Tensor& lhs_p, const Tensor& rhs_p) {
                // Copy tensors into contiguous memory if they are not already
                const auto [lhs_c, rhs_c] = [&] {
                    NoGrad guard;
                    return std::pair<Tensor, Tensor>{
                        lhs_p.is_contiguous() ? lhs_p : lhs_p.copy(),
                        rhs_p.is_contiguous() ? rhs_p : rhs_p.copy()};
                }();

                const MatmulPlan plan = make_matmul_plan(lhs_c, rhs_c);

                Tensor result = Tensor::empty(plan.out_shape, lhs_p.dtype(),
                                              lhs_p.device());
                dispatch_batched_matmul(lhs_c, rhs_c, result, plan);

                ops::detail::attach_binary_grad_fn(result, lhs_p, rhs_p, [&] {
                    return std::make_shared<autograd::detail::MatmulBackward>(
                        lhs_p, rhs_p);
                });

                return result;
            });
    }

    Tensor Tensor::matmul(const Tensor& other) const
    {
        return lighter::matmul(*this, other);
    }

    Tensor Tensor::mm(const Tensor& other) const
    {
        return lighter::matmul(*this, other);
    }

    namespace autograd::detail
    {
        Tensor matmul_swap_last2(const Tensor& tensor)
        {
            if (tensor.ndim() == 2)
                return tensor.T();

            auto shape = tensor.shape();
            auto strides = tensor.strides();
            const std::size_t rank = tensor.ndim();
            std::swap(shape[rank - 2], shape[rank - 1]);
            std::swap(strides[rank - 2], strides[rank - 1]);

            Tensor out = Tensor::empty(shape, tensor.dtype(), tensor.device());
            memory::strided_copy(
                tensor.data(), out.data(), shape, strides,
                static_cast<std::size_t>(tensor.storage_offset()),
                tensor.dtype(), tensor.device());
            return out;
        }
    } // namespace autograd::detail
} // namespace lighter
