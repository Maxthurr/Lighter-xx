#include "autograd/nodes/transfer.hpp"

#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "backends/cpu/operations/cast.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/cast.cuh"
#endif
#include "core/offset_calculator/offset_calculator.hpp"
#include "memory/data_transfer.hpp"
#include "memory/strided_copy.hpp"

#include <cstddef>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/transfer.hpp>
#include <memory>
#include <stdexcept>
#include <utility>

namespace lighter
{
    namespace
    {
        template <typename MakeNode>
        void attach_transfer_grad_fn(Tensor& result, const Tensor& input,
                                     MakeNode make_node)
        {
            if (!autograd::detail::get_grad_enabled() || !input.requires_grad())
                return;

            auto grad_fn = make_node();
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(input));
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                result, input, false, std::move(grad_fn));
        }
    } // namespace

    Tensor copy(const Tensor& input)
    {
        Tensor result =
            Tensor::empty(input.shape(), input.dtype(), input.device());
        if (input.size() > 0)
        {
            if (input.is_contiguous())
            {
                const auto* src = static_cast<const std::byte*>(input.data()) +
                                  input.storage_offset() * input.itemsize();
                memory::transfer_data(src, input.device(), result.data(),
                                      input.device(), input.bytes());
            }
            else
            {
                memory::strided_copy(input.data(), result.data(), input.shape(),
                                     input.strides(), input.storage_offset(),
                                     input.dtype(), input.device());
            }
        }

        attach_transfer_grad_fn(result, input, [] {
            return std::make_shared<autograd::detail::CopyBackward>();
        });
        return result;
    }

    Tensor to(const Tensor& input, Device device)
    {
        if (device == input.device())
            return input;

        Tensor result = Tensor::empty(input.shape(), input.dtype(), device);
        if (input.bytes() > 0)
        {
            const Device source_device = input.device();
            if (input.is_contiguous())
            {
                const auto* src = static_cast<const std::byte*>(input.data()) +
                                  input.storage_offset() * input.itemsize();
                memory::transfer_data(src, source_device, result.data(), device,
                                      input.bytes());
            }
            else
            {
                Tensor contiguous =
                    Tensor::empty(input.shape(), input.dtype(), source_device);
                memory::strided_copy(input.data(), contiguous.data(),
                                     input.shape(), input.strides(),
                                     input.storage_offset(), input.dtype(),
                                     source_device);
                memory::transfer_data(contiguous.data(), source_device,
                                      result.data(), device, input.bytes());
            }
        }

        attach_transfer_grad_fn(result, input, [&] {
            return std::make_shared<autograd::detail::ToBackward>(
                input.device(), input.dtype());
        });
        return result;
    }

    namespace
    {
        void dispatch_cast(const Tensor& input, Tensor& result)
        {
            if (result.size() == 0)
                return;

            const detail::OffsetCalculator<2> offset_calculator(
                result.shape(), {result.strides(), input.strides()},
                {result.storage_offset(), input.storage_offset()});

            dtype::dispatch_pair(
                input.dtype(), result.dtype(),
                [&]<typename SrcT, typename DstT>() {
                    const auto* src = static_cast<const SrcT*>(input.data());
                    auto* dst = static_cast<DstT*>(result.data());

                    if (result.device() == Device::CPU)
                        cpu::cast_copy<SrcT, DstT>(
                            src, dst, offset_calculator, result.size(),
                            input.storage_offset(), input.is_contiguous());
                    else if (result.device() == Device::CUDA)
                    {
#if defined(LIGHTER_ENABLE_CUDA)
                        cuda::cast_copy<SrcT, DstT>(
                            src, dst, offset_calculator, result.size(),
                            input.storage_offset(), input.is_contiguous());
#else
                        throw std::logic_error("CUDA is not enabled");
#endif
                    }
                    else
                    {
                        throw std::invalid_argument("Invalid device");
                    }
                });
        }
    } // namespace

    Tensor to(const Tensor& input, DType dtype)
    {
        if (!dtype::can_cast(input.dtype(), dtype))
            throw std::invalid_argument(
                "Unsupported dtype conversion requested");

        if (dtype == input.dtype())
            return input;

        Tensor result = Tensor::empty(input.shape(), dtype, input.device());
        dispatch_cast(input, result);

        attach_transfer_grad_fn(result, input, [&] {
            return std::make_shared<autograd::detail::ToBackward>(
                input.device(), input.dtype());
        });
        return result;
    }

    Tensor to(const Tensor& input, Device device, DType dtype)
    {
        if (device == input.device() && dtype == input.dtype())
            return input;
        if (dtype == input.dtype())
            return to(input, device);
        if (device == input.device())
            return to(input, dtype);

        if (!dtype::can_cast(input.dtype(), dtype))
            throw std::invalid_argument(
                "Unsupported dtype conversion requested");

        Tensor result = [&] {
            if (input.size() == 0)
                return Tensor::empty(input.shape(), dtype, device);

            NoGrad guard;
            const std::size_t src_size = dtype::size(input.dtype());
            const std::size_t dst_size = dtype::size(dtype);
            if (dst_size < src_size ||
                (dst_size == src_size && !input.is_contiguous()))
                return to(to(input, dtype), device);
            return to(to(input, device), dtype);
        }();

        attach_transfer_grad_fn(result, input, [&] {
            return std::make_shared<autograd::detail::ToBackward>(
                input.device(), input.dtype());
        });
        return result;
    }

    Tensor Tensor::copy() const
    {
        return lighter::copy(*this);
    }

    Tensor Tensor::to(Device device) const
    {
        return lighter::to(*this, device);
    }

    Tensor Tensor::to(DType dtype) const
    {
        return lighter::to(*this, dtype);
    }

    Tensor Tensor::to(Device device, DType dtype) const
    {
        return lighter::to(*this, device, dtype);
    }
} // namespace lighter
