#include "autograd/nodes/transfer.hpp"

#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "memory/data_transfer.hpp"
#include "memory/strided_copy.hpp"

#include <cstddef>
#include <lighter/operations/transfer.hpp>
#include <memory>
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
            return std::make_shared<autograd::detail::ToDeviceBackward>(
                input.device());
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
} // namespace lighter
