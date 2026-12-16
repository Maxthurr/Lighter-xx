#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/memory/storage.hpp>
#include <memory>
#include <optional>
#include <vector>

namespace lighter
{

    struct NewAxis
    {};

    struct Slice
    {
        std::optional<std::ptrdiff_t> start;
        std::optional<std::ptrdiff_t> stop;
        std::ptrdiff_t step = 1;
    };

    struct TensorMetadata
    {
        std::vector<std::size_t> shape;
        std::vector<std::ptrdiff_t> strides;
        std::size_t size = 0;
        std::size_t offset = 0;
        bool contiguous = false;
    };

    namespace autograd::detail
    {
        struct AutogradState;
        struct AutogradMeta;
        struct AutogradTensorAccess;
        class AutogradNode;
        class VersionCounter;
    } // namespace autograd::detail

    class Tensor
    {
    public:
        Tensor(std::vector<std::size_t> shape, DType dtype = DType::FLOAT32,
               Device device = Device::CPU, bool requires_grad = false);

        template <typename T>
        Tensor(std::vector<T> data, std::vector<std::size_t> shape,
               Device device = Device::CPU, bool requires_grad = false)
            requires requires { dtype::dtype_of_v<T>; };

        Tensor(const Tensor&) = default;
        Tensor& operator=(const Tensor&) = default;

        Tensor(Tensor&&) = default;
        Tensor& operator=(Tensor&&) = default;

        ~Tensor() = default;

        Tensor& requires_grad_(bool requires_grad = true);

        Tensor& operator+=(const Tensor& other);
        Tensor& operator-=(const Tensor& other);
        Tensor& operator*=(const Tensor& other);
        Tensor& operator/=(const Tensor& other);

        static Tensor empty(std::vector<std::size_t> shape,
                            DType dtype = DType::FLOAT32,
                            Device device = Device::CPU);
        static Tensor zeros(std::vector<std::size_t> shape,
                            DType dtype = DType::FLOAT32,
                            Device device = Device::CPU);
        static Tensor ones(std::vector<std::size_t> shape,
                           DType dtype = DType::FLOAT32,
                           Device device = Device::CPU);
        static Tensor full(std::vector<std::size_t> shape, double value,
                           DType dtype = DType::FLOAT32,
                           Device device = Device::CPU);

        static Tensor empty_like(const Tensor& tensor,
                                 std::optional<DType> dtype = std::nullopt,
                                 std::optional<Device> device = std::nullopt);
        static Tensor zeros_like(const Tensor& tensor,
                                 std::optional<DType> dtype = std::nullopt,
                                 std::optional<Device> device = std::nullopt);
        static Tensor ones_like(const Tensor& tensor,
                                std::optional<DType> dtype = std::nullopt,
                                std::optional<Device> device = std::nullopt);
        static Tensor full_like(const Tensor& tensor, double value,
                                std::optional<DType> dtype = std::nullopt,
                                std::optional<Device> device = std::nullopt);

        Tensor copy() const;
        Tensor to(Device device) const;

        // Tensor view operations
        Tensor flatten() const;
        Tensor T() const;
        Tensor
        squeeze(const std::optional<std::ptrdiff_t> dim = std::nullopt) const;
        Tensor unsqueeze(std::ptrdiff_t dim) const;

        void backward();
        void backward(const Tensor& gradient);

        template <typename... Indices>
        Tensor operator[](Indices&&... indices) const
            requires(sizeof...(Indices) > 0);

        template <typename ItemType>
        ItemType item() const
            requires requires { dtype::dtype_of_v<ItemType>; };

        [[nodiscard]] std::size_t size() const noexcept
        {
            return metadata_.size;
        }
        [[nodiscard]] std::size_t bytes() const noexcept
        {
            return metadata_.size * dtype::size(dtype_);
        }
        [[nodiscard]] std::size_t itemsize() const noexcept
        {
            return dtype::size(dtype_);
        }
        [[nodiscard]] std::size_t ndim() const noexcept
        {
            return metadata_.shape.size();
        }
        [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept
        {
            return metadata_.shape;
        }
        [[nodiscard]] const std::vector<std::ptrdiff_t>&
        strides() const noexcept
        {
            return metadata_.strides;
        }
        [[nodiscard]] bool is_contiguous() const noexcept
        {
            return metadata_.contiguous;
        }
        [[nodiscard]] std::size_t offset() const { return metadata_.offset; }
        [[nodiscard]] DType dtype() const noexcept { return dtype_; }
        [[nodiscard]] std::size_t version() const noexcept;
        [[nodiscard]] bool requires_grad() const noexcept;
        [[nodiscard]] bool is_leaf() const noexcept;
        [[nodiscard]] std::optional<Tensor> grad() const;
        [[nodiscard]] Device device() const noexcept
        {
            return storage_.device();
        }

        [[nodiscard]] void* data() noexcept { return storage_.data(); }
        [[nodiscard]] const void* data() const noexcept
        {
            return storage_.data();
        }

    private:
#ifdef LIGHTER_ENABLE_TEST_ACCESS
        friend struct TensorTestAccess;
#endif
        friend struct autograd::detail::AutogradTensorAccess;

        void get_item(void* dst, std::size_t size) const;
        void copy_from_host(const void* source);
        void update_contiguity() noexcept;
        autograd::detail::AutogradMeta& ensure_autograd_meta() const;
        void prepare_operation_result(
            const Tensor& input, bool is_view,
            std::shared_ptr<autograd::detail::AutogradNode> grad_fn = {});

        DType dtype_;
        TensorMetadata metadata_;
        std::shared_ptr<autograd::detail::AutogradState> autograd_state_;
        std::shared_ptr<autograd::detail::VersionCounter> version_counter_;
        memory::Storage storage_;
    };
} // namespace lighter

#include "tensor.hxx"
