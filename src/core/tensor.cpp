#include "autograd/autograd_metadata.hpp"
#include "autograd/autograd_tensor_access.hpp"
#include "autograd/engine/autograd_engine.hpp"
#include "autograd/grad_mode.hpp"
#include "autograd/version_counter.hpp"
#include "memory/data_transfer.hpp"
#include "memory/fill_memory.hpp"
#include "memory/strided_copy.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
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
#pragma region Utils
    namespace
    {
        bool compute_contiguity(const std::vector<std::size_t>& shape,
                                const std::vector<std::ptrdiff_t>& strides)
        {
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

            const bool contiguous = compute_contiguity(shape, strides);
            return {std::move(shape), std::move(strides), size, 0, contiguous};
        }

        std::size_t compute_bytes(std::size_t size, DType dtype)
        {
            const std::size_t itemsize = lighter::dtype::size(dtype);
            if (size > std::numeric_limits<std::size_t>::max() / itemsize)
                throw std::overflow_error("Tensor byte size overflows size_t.");

            return size * itemsize;
        }

        template <typename T> T checked_integer_value(double value)
        {
            if (!std::isfinite(value))
                throw std::invalid_argument(
                    "Cannot fill an integer tensor with a non-finite value");

            const long double truncated =
                std::trunc(static_cast<long double>(value));
            if (truncated < static_cast<long double>(
                                std::numeric_limits<T>::lowest()) ||
                truncated >
                    static_cast<long double>(std::numeric_limits<T>::max()))
                throw std::out_of_range(
                    "Fill value is outside the tensor dtype range");

            return static_cast<T>(truncated);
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

#pragma endregion
#pragma region Public

    Tensor::Tensor(std::vector<std::size_t> shape, DType dtype, Device device,
                   bool requires_grad)
        : dtype_(dtype)
        , metadata_(make_metadata(shape))
        , autograd_state_(std::make_shared<autograd::detail::AutogradState>())
        , version_counter_(std::make_shared<autograd::detail::VersionCounter>())
        , storage_(compute_bytes(metadata_.size, dtype), device)
    {
        if (requires_grad)
            ensure_autograd_meta().requires_grad = true;
    }

    Tensor& Tensor::requires_grad_(bool requires_grad)
    {
        if (!requires_grad && !autograd_state_->meta)
            return *this;

        ensure_autograd_meta().requires_grad = requires_grad;
        return *this;
    }

    Tensor& Tensor::operator+=(const Tensor& other)
    {
        (void)other;
        throw std::logic_error("Not implemented yet");
    }

    Tensor& Tensor::operator-=(const Tensor& other)
    {
        (void)other;
        throw std::logic_error("Not implemented yet");
    }

    Tensor& Tensor::operator*=(const Tensor& other)
    {
        (void)other;
        throw std::logic_error("Not implemented yet");
    }

    Tensor& Tensor::operator/=(const Tensor& other)
    {
        (void)other;
        throw std::logic_error("Not implemented yet");
    }

    Tensor Tensor::empty(std::vector<std::size_t> shape, DType dtype,
                         Device device)
    {
        return {shape, dtype, device};
    }

    Tensor Tensor::zeros(std::vector<std::size_t> shape, DType dtype,
                         Device device)
    {
        return full(std::move(shape), 0, dtype, device);
    }

    Tensor Tensor::ones(std::vector<std::size_t> shape, DType dtype,
                        Device device)
    {
        return full(std::move(shape), 1, dtype, device);
    }

    Tensor Tensor::full(std::vector<std::size_t> shape, double value,
                        DType dtype, Device device)
    {
        Tensor tensor{std::move(shape), dtype, device};

        dtype::dispatch(dtype, [&]<typename T> {
            if constexpr (std::same_as<T, bool>)
            {
                const bool typed_value = value != 0;
                memory::fill_memory(tensor.data(), dtype, &typed_value,
                                    tensor.device(), tensor.size());
            }
            else if constexpr (std::integral<T>)
            {
                const T typed_value = checked_integer_value<T>(value);
                memory::fill_memory(tensor.data(), dtype, &typed_value,
                                    tensor.device(), tensor.size());
            }
            else
            {
                const T typed_value = static_cast<T>(value);
                memory::fill_memory(tensor.data(), dtype, &typed_value,
                                    tensor.device(), tensor.size());
            }
        });

        return tensor;
    }

    Tensor Tensor::empty_like(const Tensor& tensor, std::optional<DType> dtype,
                              std::optional<Device> device)
    {
        return empty(tensor.shape(), dtype.value_or(tensor.dtype()),
                     device.value_or(tensor.device()));
    }

    Tensor Tensor::zeros_like(const Tensor& tensor, std::optional<DType> dtype,
                              std::optional<Device> device)
    {
        return zeros(tensor.shape(), dtype.value_or(tensor.dtype()),
                     device.value_or(tensor.device()));
    }

    Tensor Tensor::ones_like(const Tensor& tensor, std::optional<DType> dtype,
                             std::optional<Device> device)
    {
        return ones(tensor.shape(), dtype.value_or(tensor.dtype()),
                    device.value_or(tensor.device()));
    }

    Tensor Tensor::full_like(const Tensor& tensor, double value,
                             std::optional<DType> dtype,
                             std::optional<Device> device)
    {
        return full(tensor.shape(), value, dtype.value_or(tensor.dtype()),
                    device.value_or(tensor.device()));
    }

    Tensor Tensor::copy() const
    {
        Tensor t{shape(), dtype(), device()};
        // TODO Add corresponding autograd node
        t.prepare_operation_result(*this, false);
        if (size() == 0)
            return t;

        if (is_contiguous())
        {
            const auto* src = static_cast<const std::byte*>(data()) +
                              storage_offset() * itemsize();
            lighter::memory::transfer_data(src, device(), t.data(), device(),
                                           bytes());
        }
        else
            lighter::memory::strided_copy(data(), t.data(), shape(), strides(),
                                          storage_offset(), dtype(), device());

        return t;
    }

    Tensor Tensor::to(Device device) const
    {
        if (device == this->device())
            return *this;

        Tensor t{metadata_.shape, dtype_, device};
        // TODO Add corresponding autograd node
        t.prepare_operation_result(*this, false);
        if (bytes() == 0)
            return t;

        const Device source_device = this->device();
        if (is_contiguous())
        {
            const auto* src = static_cast<const std::byte*>(data()) +
                              storage_offset() * itemsize();
            lighter::memory::transfer_data(src, source_device, t.data(), device,
                                           bytes());
        }
        else
        {
            Tensor contiguous{shape(), dtype(), source_device};
            lighter::memory::strided_copy(data(), contiguous.data(), shape(),
                                          strides(), storage_offset(), dtype(),
                                          source_device);
            lighter::memory::transfer_data(contiguous.data(), source_device,
                                           t.data(), device, bytes());
        }

        return t;
    }

    Tensor Tensor::flatten() const
    {
        const bool makes_copy = get_last_flattenable_dim(*this) != 0;
        if (makes_copy)
        {
            Tensor t{{metadata_.size}, dtype(), device()};
            // TODO Add corresponding autograd node
            t.prepare_operation_result(*this, false);
            memory::strided_copy(data(), t.data(), shape(), strides(),
                                 metadata_.storage_offset, dtype(), device());
            return t;
        }

        Tensor t{*this};
        // TODO Add corresponding autograd node
        t.prepare_operation_result(*this, true);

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
        t.update_contiguity();
        return t;
    }

    Tensor Tensor::T() const
    {
        Tensor t{*this};
        // TODO Add corresponding autograd node
        t.prepare_operation_result(*this, true);
        std::reverse(t.metadata_.shape.begin(), t.metadata_.shape.end());
        std::reverse(t.metadata_.strides.begin(), t.metadata_.strides.end());
        t.update_contiguity();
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
            // TODO Add corresponding autograd node
            t.prepare_operation_result(*this, true);
            if (metadata_.shape[d] == 1)
            {
                t.metadata_.shape.erase(t.metadata_.shape.begin() + d);
                t.metadata_.strides.erase(t.metadata_.strides.begin() + d);
                t.update_contiguity();
            }

            return t;
        }
        else
        {
            Tensor t{*this};
            // TODO Add corresponding autograd node
            t.prepare_operation_result(*this, true);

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
            t.update_contiguity();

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
        // TODO Add corresponding autograd node
        t.prepare_operation_result(*this, true);

        const auto stride =
            dim < ndims ?
                checked_multiply(strides()[dim],
                                 static_cast<std::ptrdiff_t>(shape()[dim]),
                                 "the unsqueeze stride") :
                1;

        t.metadata_.shape.emplace(t.shape().begin() + dim, 1);
        t.metadata_.strides.emplace(t.strides().begin() + dim, stride);
        t.update_contiguity();

        return t;
    }

    void Tensor::backward()
    {
        if (size() != 1)
            throw std::invalid_argument(
                "Implicit gradient requires a single-element tensor");

        if (!requires_grad())
            throw std::runtime_error("Tensor does not require gradients");

        Tensor gradient = Tensor::ones_like(*this);
        auto& meta = ensure_autograd_meta();
        auto root = meta.grad_fn;
        if (!root)
            root = autograd::detail::AutogradTensorAccess::
                get_or_create_grad_accumulator(*this);

        autograd::detail::backward(std::move(root), gradient);
    }

    void Tensor::backward(const Tensor& gradient)
    {
        if (!requires_grad())
            throw std::runtime_error("This tensor does not require gradients");

        if (shape() != gradient.shape())
            throw std::invalid_argument(
                "Gradient does not match the tensor's shape");
        if (dtype() != gradient.dtype())
            throw std::invalid_argument(
                "Gradient does not match the tensor's dtype");
        if (device() != gradient.device())
            throw std::invalid_argument(
                "Gradient does not match the tensor's device");

        auto& meta = ensure_autograd_meta();
        auto root = meta.grad_fn;
        if (!root)
            root = autograd::detail::AutogradTensorAccess::
                get_or_create_grad_accumulator(*this);

        autograd::detail::backward(std::move(root), gradient);
    }

#pragma endregion
#pragma region Getters

    std::size_t Tensor::version() const noexcept
    {
        return version_counter_->count();
    }

    bool Tensor::requires_grad() const noexcept
    {
        return autograd_state_->meta && autograd_state_->meta->requires_grad;
    }

    bool Tensor::is_leaf() const noexcept
    {
        return !autograd_state_->meta || autograd_state_->meta->is_leaf;
    }

    std::optional<Tensor> Tensor::grad() const
    {
        if (!autograd_state_->meta)
            return std::nullopt;

        return autograd_state_->meta->grad;
    }

#pragma endregion
#pragma region Private

    void Tensor::get_item(void* dst, std::size_t size) const
    {
        const auto* src =
            static_cast<const std::byte*>(data()) +
            metadata_.storage_offset * static_cast<std::ptrdiff_t>(itemsize());

        lighter::memory::transfer_data(src, device(), dst, Device::CPU, size);
    }

    void Tensor::copy_from_host(const void* source)
    {
        memory::transfer_data(source, Device::CPU, data(), device(), bytes());
    }

    void Tensor::update_contiguity() noexcept
    {
        metadata_.contiguous =
            compute_contiguity(metadata_.shape, metadata_.strides);
    }

    autograd::detail::AutogradMeta& Tensor::ensure_autograd_meta() const
    {
        if (!autograd_state_->meta)
            autograd_state_->meta =
                std::make_shared<autograd::detail::AutogradMeta>();

        return *autograd_state_->meta;
    }

    void Tensor::prepare_operation_result(
        const Tensor& input, bool is_view,
        std::shared_ptr<autograd::detail::AutogradNode> grad_fn)
    {
        if (is_view)
            autograd_state_ =
                std::make_shared<autograd::detail::AutogradState>();

        if (!autograd::detail::get_grad_enabled() || !input.requires_grad())
            return;

        auto& autograd_meta = ensure_autograd_meta();
        autograd_meta.requires_grad = true;
        autograd_meta.is_leaf = false;
        if (grad_fn)
        {
            autograd_meta.grad_fn = std::move(grad_fn);
            autograd_meta.grad_accumulator.reset();
        }
    }
#pragma endregion
} // namespace lighter
