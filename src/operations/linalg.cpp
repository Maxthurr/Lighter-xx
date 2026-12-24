#include "autograd/nodes/linalg.hpp"

#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "autograd/nodes/linalg.hpp"
#include "backends/cpu/operations/matmul.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/matmul.cuh"
#endif
#include "operations/detail/pre_op.hpp"

#include <cstddef>
#include <format>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/linalg.hpp>
#include <memory>
#include <stdexcept>
#include <utility>

namespace lighter
{
    Tensor matmul(const Tensor& lhs, const Tensor& rhs)
    {
        detail::check_device_dtype(lhs, rhs);
        if (lhs.dtype() == DType::BOOL)
            throw std::invalid_argument("matmul does not support bool tensors");

        if (lhs.ndim() != 2 || rhs.ndim() != 2)
            throw std::invalid_argument(
                std::format("matmul currently only supports 2-D tensors (got "
                            "{}-D and {}-D)",
                            lhs.ndim(), rhs.ndim()));

        const std::size_t m = lhs.shape()[0];
        const std::size_t k = lhs.shape()[1];
        const std::size_t k_rhs = rhs.shape()[0];
        const std::size_t n = rhs.shape()[1];

        if (k != k_rhs)
            throw std::invalid_argument(std::format(
                "matmul inner dimensions do not match ({} vs {})", k, k_rhs));

        const Tensor lhs_c = lhs.is_contiguous() ? lhs : lhs.copy();
        const Tensor rhs_c = rhs.is_contiguous() ? rhs : rhs.copy();

        Tensor result = Tensor::empty({m, n}, lhs.dtype(), lhs.device());

        dtype::dispatch(lhs.dtype(), [&]<typename T>() {
            if constexpr (!std::is_same_v<T, bool>)
            {
                if (lhs.device() == Device::CPU)
                    cpu::matmul_2d<T>(static_cast<const T*>(lhs_c.data()),
                                      static_cast<const T*>(rhs_c.data()),
                                      static_cast<T*>(result.data()), m, k, n);
                else if (lhs.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::matmul_2d<T>(static_cast<const T*>(lhs_c.data()),
                                       static_cast<const T*>(rhs_c.data()),
                                       static_cast<T*>(result.data()), m, k, n);
#else
                    throw std::logic_error("CUDA is not enabled");
#endif
                }
            }
        });

        if (autograd::detail::get_grad_enabled() &&
            (lhs.requires_grad() || rhs.requires_grad()))
        {
            auto grad_fn =
                std::make_shared<autograd::detail::MatmulBackward>(lhs, rhs);
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(lhs));
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(rhs));

            const Tensor& tracked_input = lhs.requires_grad() ? lhs : rhs;
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                result, tracked_input, false, std::move(grad_fn));
        }

        return result;
    }

    Tensor Tensor::matmul(const Tensor& other) const
    {
        return lighter::matmul(*this, other);
    }

    Tensor Tensor::mm(const Tensor& other) const
    {
        return lighter::matmul(*this, other);
    }
} // namespace lighter
