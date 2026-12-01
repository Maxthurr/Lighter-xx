#include "memory/data_transfer.hpp"

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/memory/storage.hpp>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lighter
{
    namespace
    {
        TensorMetadata make_metadata(std::vector<std::size_t> shape)
        {
            if (!shape.size())
                throw std::invalid_argument("Tensor shape cannot be empty.");

            std::size_t size = 1;
            for (const std::size_t dim : shape)
            {
                if (dim == 0)
                    throw std::invalid_argument(
                        "Tensor shape cannot contain zero dimensions.");
                if (size > std::numeric_limits<std::size_t>::max() / dim)
                    throw std::overflow_error(
                        "Tensor element count overflows size_t.");

                size *= dim;
            }

            if (size > static_cast<std::size_t>(
                           std::numeric_limits<std::ptrdiff_t>::max()))
                throw std::overflow_error(
                    "Tensor element count exceeds ptrdiff_t range.");

            std::vector<std::ptrdiff_t> strides(shape.size(), 1);
            for (std::size_t i = shape.size() - 1; i > 0; --i)
                strides[i - 1] =
                    strides[i] * static_cast<std::ptrdiff_t>(shape[i]);

            return {std::move(shape), std::move(strides), size};
        }

        std::size_t compute_bytes(std::size_t size, DType dtype)
        {
            const std::size_t itemsize = lighter::dtype::size(dtype);
            if (size > std::numeric_limits<std::size_t>::max() / itemsize)
                throw std::overflow_error("Tensor byte size overflows size_t.");

            return size * itemsize;
        }

    } // namespace

    Tensor::Tensor(std::vector<std::size_t> shape, DType dtype, Device device)
        : dtype_(dtype)
        , metadata_(make_metadata(shape))
        , storage_(compute_bytes(metadata_.size, dtype), device)
    {}

    Tensor Tensor::to(Device device) const
    {
        if (device == this->device())
            return *this;

        Tensor t{metadata_.shape, dtype_, device};

        lighter::memory::transfer_data(data(), this->device(), t.data(), device,
                                       bytes());

        return t;
    }

    void Tensor::get_item(void* dst, std::size_t size) const
    {
        const std::size_t byte_offset = metadata_.offset * itemsize();
        const auto* src = static_cast<const std::byte*>(data()) + byte_offset;

        lighter::memory::transfer_data(src, device(), dst, Device::CPU, size);
    }
} // namespace lighter
