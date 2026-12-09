#include "autograd/autograd_metadata.hpp"
#include "autograd/version_counter.hpp"
#include "memory/data_transfer.hpp"
#include "memory/strided_copy.hpp"
#include "memory/zero_memory.hpp"

#include <algorithm>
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
            const bool has_zero_dimension =
                std::ranges::find(shape, 0) != shape.end();

            std::size_t size = has_zero_dimension ? 0 : 1;
            if (!has_zero_dimension)
            {
                for (const std::size_t dim : shape)
                {
                    if (size > std::numeric_limits<std::size_t>::max() / dim)
                        throw std::overflow_error(
                            "Tensor element count overflows size_t.");

                    size *= dim;
                }
            }

            if (size > static_cast<std::size_t>(
                           std::numeric_limits<std::ptrdiff_t>::max()))
                throw std::overflow_error(
                    "Tensor element count exceeds ptrdiff_t range.");

            std::vector<std::ptrdiff_t> strides(shape.size(), 1);
            std::ptrdiff_t stride = 1;
            for (std::size_t i = shape.size(); i > 0; --i)
            {
                const std::size_t axis = i - 1;
                if (shape[axis] >
                    static_cast<std::size_t>(
                        std::numeric_limits<std::ptrdiff_t>::max()))
                    throw std::overflow_error(
                        "Tensor dimension exceeds ptrdiff_t range.");

                strides[axis] = stride;
                const auto dimension = static_cast<std::ptrdiff_t>(shape[axis]);
                if (dimension != 0 &&
                    stride >
                        std::numeric_limits<std::ptrdiff_t>::max() / dimension)
                    throw std::overflow_error("Tensor stride overflows.");

                stride *= dimension;
            }

            return {std::move(shape), std::move(strides), size};
        }

        std::size_t compute_bytes(std::size_t size, DType dtype)
        {
            const std::size_t itemsize = lighter::dtype::size(dtype);
            if (size > std::numeric_limits<std::size_t>::max() / itemsize)
                throw std::overflow_error("Tensor byte size overflows size_t.");

            return size * itemsize;
        }

        bool is_contiguous(const Tensor& tensor)
        {
            const auto& shape = tensor.shape();
            const auto& strides = tensor.strides();
            std::ptrdiff_t expected_stride = 1;

            for (std::size_t axis = shape.size(); axis > 0; --axis)
            {
                const std::size_t dim = axis - 1;
                if (shape[dim] == 1)
                    continue;

                if (strides[dim] != expected_stride)
                    return false;

                expected_stride *= static_cast<std::ptrdiff_t>(shape[dim]);
            }

            return true;
        }

        std::size_t get_last_flattenable_dim(const Tensor& tensor)
        {
            const auto& shape = tensor.shape();
            const auto& strides = tensor.strides();

            if (shape.empty())
                return 0;

            std::size_t last_non_singleton = shape.size();
            while (last_non_singleton > 0 && shape[last_non_singleton - 1] == 1)
                --last_non_singleton;

            if (last_non_singleton == 0)
                return 0;

            --last_non_singleton;
            std::ptrdiff_t expected_stride = strides[last_non_singleton];

            // Find the first dimension that breaks contiguity
            for (std::size_t i = last_non_singleton; i > 0; --i)
            {
                const std::size_t dim = i - 1;
                expected_stride *= static_cast<std::ptrdiff_t>(shape[dim + 1]);

                if (shape[dim] != 1 && strides[dim] != expected_stride)
                    return dim + 1;
            }

            return 0;
        }

    } // namespace

    Tensor::Tensor(std::vector<std::size_t> shape, DType dtype, Device device,
                   bool requires_grad)
        : dtype_(dtype)
        , metadata_(make_metadata(shape))
        , autograd_meta_{requires_grad ?
                             std::make_shared<autograd::detail::AutogradMeta>(
                                 true) :
                             nullptr}
        , version_counter_(
              std::make_shared<autograd::detail::VersionCounter>())
        , storage_(compute_bytes(metadata_.size, dtype), device)
    {}

    std::size_t Tensor::version() const noexcept
    {
        return version_counter_->count();
    }

    autograd::detail::AutogradMeta& Tensor::ensure_autograd_meta()
    {
        if (!autograd_meta_)
            autograd_meta_ = std::make_shared<autograd::detail::AutogradMeta>();

        return *autograd_meta_;
    }

    bool Tensor::requires_grad() const noexcept
    {
        return autograd_meta_ && autograd_meta_->requires_grad;
    }

    bool Tensor::is_leaf() const noexcept
    {
        return !autograd_meta_ || autograd_meta_->is_leaf;
    }

    Tensor& Tensor::requires_grad_(bool requires_grad)
    {
        if (!requires_grad && !autograd_meta_)
            return *this;

        ensure_autograd_meta().requires_grad = requires_grad;
        return *this;
    }

    std::optional<Tensor> Tensor::grad() const
    {
        if (!autograd_meta_)
            return std::nullopt;

        return autograd_meta_->grad;
    }

    void Tensor::copy_from_host(const void* source)
    {
        memory::transfer_data(source, Device::CPU, data(), device(), bytes());
    }

    Tensor Tensor::empty(std::vector<std::size_t> shape, DType dtype,
                         Device device)
    {
        return {shape, dtype, device};
    }

    Tensor Tensor::zeros(std::vector<std::size_t> shape, DType dtype,
                         Device device)
    {
        Tensor t{shape, dtype, device};
        if (t.bytes())
            memory::zero_memory(t.data(), device, t.bytes());

        return t;
    }

    Tensor Tensor::copy() const
    {
        Tensor t{shape(), dtype(), device(), requires_grad()};
        if (size() == 0)
            return t;

        if (is_contiguous(*this))
        {
            const auto* src =
                static_cast<const std::byte*>(data()) + offset() * itemsize();
            lighter::memory::transfer_data(src, device(), t.data(), device(),
                                           bytes());
        }
        else
            lighter::memory::strided_copy(data(), t.data(), shape(), strides(),
                                          offset(), dtype(), device());

        return t;
    }

    Tensor Tensor::to(Device device) const
    {
        if (device == this->device())
            return *this;

        Tensor t{metadata_.shape, dtype_, device};
        if (bytes() == 0)
            return t;

        lighter::memory::transfer_data(data(), this->device(), t.data(), device,
                                       bytes());

        return t;
    }

    Tensor Tensor::flatten() const
    {
        if (get_last_flattenable_dim(*this) != 0)
        {
            Tensor t{{metadata_.size}, dtype(), device()};
            memory::strided_copy(data(), t.data(), shape(), strides(),
                                 metadata_.offset, dtype(), device());
            return t;
        }

        Tensor t{*this};

        // Compute flattened view stride
        std::ptrdiff_t flattened_stride = 1;
        for (std::size_t i = shape().size(); i > 0; --i)
        {
            const std::size_t dim = i - 1;
            if (shape()[dim] != 1)
            {
                flattened_stride = strides()[dim];
                break;
            }
        }

        t.metadata_.shape = {size()};
        t.metadata_.strides = {flattened_stride};
        return t;
    }

    Tensor Tensor::T() const
    {
        Tensor t{*this};
        std::reverse(t.metadata_.shape.begin(), t.metadata_.shape.end());
        std::reverse(t.metadata_.strides.begin(), t.metadata_.strides.end());
        return t;
    }

    Tensor Tensor::squeeze(const std::optional<std::ptrdiff_t> dim) const
    {
        if (dim.has_value())
        {
            std::ptrdiff_t d = dim.value();
            const auto ndims = static_cast<std::ptrdiff_t>(ndim());
            if (d < 0)
                d += ndims;

            if (d < 0 || d >= ndims)
                throw std::invalid_argument("Index out of bounds");

            Tensor t{*this};
            if (metadata_.shape[d] == 1)
            {
                t.metadata_.shape.erase(t.metadata_.shape.begin() + d);
                t.metadata_.strides.erase(t.metadata_.strides.begin() + d);
            }

            return t;
        }
        else
        {
            Tensor t{*this};

            std::vector<std::size_t> new_shape;
            std::vector<std::ptrdiff_t> new_strides;

            for (std::size_t i = 0; i < ndim(); ++i)
            {
                const auto d = shape()[i];
                if (d != 1)
                {
                    new_shape.push_back(d);
                    new_strides.push_back(strides()[i]);
                }
            }

            t.metadata_.shape = new_shape;
            t.metadata_.strides = new_strides;

            return t;
        }
    }

    Tensor Tensor::unsqueeze(std::ptrdiff_t dim) const
    {
        const auto ndims = static_cast<std::ptrdiff_t>(ndim());
        if (dim < 0)
            dim += ndims + 1;

        if (dim < 0 || dim > ndims)
            throw std::invalid_argument("Index out of bounds");

        Tensor t{*this};

        const auto stride =
            dim < ndims ?
                checked_multiply(strides()[dim],
                                 static_cast<std::ptrdiff_t>(shape()[dim]),
                                 "the unsqueeze stride") :
                1;

        t.metadata_.shape.emplace(t.shape().begin() + dim, 1);
        t.metadata_.strides.emplace(t.strides().begin() + dim, stride);

        return t;
    }

    void Tensor::get_item(void* dst, std::size_t size) const
    {
        const std::size_t byte_offset = metadata_.offset * itemsize();
        const auto* src = static_cast<const std::byte*>(data()) + byte_offset;

        lighter::memory::transfer_data(src, device(), dst, Device::CPU, size);
    }
} // namespace lighter
