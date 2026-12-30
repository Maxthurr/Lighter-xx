#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/scalar.hpp>
#include <lighter/memory/storage.hpp>
#include <memory>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace lighter
{

    /** @brief Tag used to insert a size-one axis during tensor indexing. */
    struct NewAxis
    {};

    /**
     * @brief Describes a one-dimensional tensor slice.
     *
     * Bounds follow Python-style slicing rules, including negative bounds.
     * A zero step is invalid; a negative step traverses the axis backwards.
     */
    struct Slice
    {
        /** @brief Inclusive start bound; defaults to the first element. */
        std::optional<std::ptrdiff_t> start;
        /** @brief Exclusive stop bound; defaults to the end of the axis. */
        std::optional<std::ptrdiff_t> stop;
        /** @brief Distance between selected elements; must be non zero. */
        std::ptrdiff_t step = 1;
    };

    /**
     * @brief Shape, strides, storage offset, and layout information for a
     * tensor.
     */
    struct TensorMetadata
    {
        /** @brief Number of elements along each axis. */
        std::vector<std::size_t> shape;
        /** @brief Distance in elements between adjacent positions on each axis.
         */
        std::vector<std::ptrdiff_t> strides;
        /** @brief Total number of elements. */
        std::size_t size = 0;
        /** @brief Element offset of the tensor's first element in its storage.
         */
        std::ptrdiff_t storage_offset = 0;
        /** @brief Whether elements are laid out contiguously in memory. */
        bool contiguous = false;
    };

    struct ExtremumResult;
    class Tensor;

    namespace detail
    {
        struct TensorViewAccess;
        using TensorIndex = std::variant<std::ptrdiff_t, Slice, NewAxis>;
        Tensor index_tensor(const Tensor& input,
                            std::span<const TensorIndex> indices);
    } // namespace detail

    namespace autograd::detail
    {
        struct AutogradState;
        struct AutogradMeta;
        struct AutogradTensorAccess;
        class AutogradNode;
        class VersionCounter;
    } // namespace autograd::detail

    /**
     * @brief Represents typed, multidimensional data stored on a CPU or CUDA
     * device.
     *
     * Tensors support strided views and optional gradient tracking.
     */
    class Tensor
    {
    public:
        /**
         * @brief Creates a tensor with the requested shape, dtype, and device.
         * @param shape Number of elements along each axis.
         * @param dtype Element type.
         * @param device Storage device.
         * @param requires_grad Whether to track operations for gradient
         *                      computation.
         *
         * The allocated element values are not initialized.
         */
        Tensor(std::vector<std::size_t> shape, DType dtype = DType::FLOAT32,
               Device device = Device::CPU, bool requires_grad = false);

        /**
         * @brief Creates a tensor from host data.
         * @param data Values to copy into the tensor.
         * @param shape Number of elements along each axis; its product must
         *              equal the number of values.
         * @param device Storage device.
         * @param requires_grad Whether to track operations for gradient
         *                      computation.
         *
         * The tensor dtype is inferred from the element type of @p data.
         */
        template <typename T>
        Tensor(std::vector<T> data, std::vector<std::size_t> shape,
               Device device = Device::CPU, bool requires_grad = false)
            requires requires { dtype::dtype_of_v<T>; };

        Tensor(const Tensor&) = default;
        Tensor& operator=(const Tensor&) = default;

        Tensor(Tensor&&) = default;
        Tensor& operator=(Tensor&&) = default;

        ~Tensor() = default;

        /**
         * @brief Enables or disables gradient tracking for this tensor.
         * @param requires_grad Whether subsequent operations should be tracked.
         * @return A reference to this tensor.
         */
        Tensor& requires_grad_(bool requires_grad = true);

        /**
         * @brief Adds another tensor to this tensor in place.
         * @param other Right-hand operand, broadcastable to this tensor's
         * shape.
         * @return A reference to this tensor.
         * @throws std::runtime_error If this tensor is a leaf requiring
         *         gradients while gradient tracking is enabled.
         * @throws std::logic_error If this tensor is not contiguous.
         * @throws std::invalid_argument If devices differ, @p other cannot be
         *         safely cast to this tensor's dtype, or the broadcast output
         *         shape does not match this tensor's shape.
         */
        Tensor& operator+=(const Tensor& other);
        /**
         * @brief Adds a scalar value to this tensor in place.
         * @param other Scalar value converted to this tensor's dtype.
         * @return A reference to this tensor.
         * @throws std::runtime_error If this tensor is a leaf requiring
         *         gradients while gradient tracking is enabled.
         * @throws std::logic_error If this tensor is not contiguous.
         * @throws std::invalid_argument If @p other cannot be represented in
         *         this tensor's integer dtype.
         */
        Tensor& operator+=(Scalar other);
        /**
         * @brief Subtracts another tensor from this tensor in place.
         * @param other Right-hand operand, broadcastable to this tensor's
         * shape.
         * @return A reference to this tensor.
         * @throws std::runtime_error If this tensor is a leaf requiring
         *         gradients while gradient tracking is enabled.
         * @throws std::logic_error If this tensor is not contiguous.
         * @throws std::invalid_argument If devices differ, @p other cannot be
         *         safely cast to this tensor's dtype, or the broadcast output
         *         shape does not match this tensor's shape.
         */
        Tensor& operator-=(const Tensor& other);
        /**
         * @brief Subtracts a scalar value from this tensor in place.
         * @param other Scalar value converted to this tensor's dtype.
         * @return A reference to this tensor.
         * @throws std::runtime_error If this tensor is a leaf requiring
         *         gradients while gradient tracking is enabled.
         * @throws std::logic_error If this tensor is not contiguous.
         * @throws std::invalid_argument If @p other cannot be represented in
         *         this tensor's integer dtype.
         */
        Tensor& operator-=(Scalar other);
        /**
         * @brief Multiplies this tensor by another tensor in place.
         * @param other Right-hand operand, broadcastable to this tensor's
         * shape.
         * @return A reference to this tensor.
         * @throws std::runtime_error If this tensor is a leaf requiring
         *         gradients while gradient tracking is enabled.
         * @throws std::logic_error If this tensor is not contiguous.
         * @throws std::invalid_argument If devices differ, @p other cannot be
         *         safely cast to this tensor's dtype, or the broadcast output
         *         shape does not match this tensor's shape.
         */
        Tensor& operator*=(const Tensor& other);
        /**
         * @brief Multiplies this tensor by a scalar value in place.
         * @param other Scalar value converted to this tensor's dtype.
         * @return A reference to this tensor.
         * @throws std::runtime_error If this tensor is a leaf requiring
         *         gradients while gradient tracking is enabled.
         * @throws std::logic_error If this tensor is not contiguous.
         * @throws std::invalid_argument If @p other cannot be represented in
         *         this tensor's integer dtype.
         */
        Tensor& operator*=(Scalar other);
        /**
         * @brief Divides this tensor by another tensor in place.
         * @param other Right-hand operand, broadcastable to this tensor's
         * shape.
         * @return A reference to this tensor.
         * @throws std::runtime_error If this tensor is a leaf requiring
         *         gradients while gradient tracking is enabled.
         * @throws std::logic_error If this tensor is not contiguous.
         * @throws std::invalid_argument If devices differ, @p other cannot be
         *         safely cast to this tensor's dtype, or the broadcast output
         *         shape does not match this tensor's shape.
         */
        Tensor& operator/=(const Tensor& other);
        /**
         * @brief Divides this tensor by a scalar value in place.
         * @param other Scalar value converted to this tensor's dtype.
         * @return A reference to this tensor.
         * @throws std::runtime_error If this tensor is a leaf requiring
         *         gradients while gradient tracking is enabled.
         * @throws std::logic_error If this tensor is not contiguous.
         * @throws std::invalid_argument If @p other cannot be represented in
         *         this tensor's integer dtype.
         */
        Tensor& operator/=(Scalar other);

        /**
         * @brief Creates a tensor with uninitialized values.
         * @param shape Number of elements along each axis.
         * @param dtype Element type.
         * @param device Storage device.
         */
        static Tensor empty(std::vector<std::size_t> shape,
                            DType dtype = DType::FLOAT32,
                            Device device = Device::CPU);
        /** @brief Creates a tensor filled with zero. */
        static Tensor zeros(std::vector<std::size_t> shape,
                            DType dtype = DType::FLOAT32,
                            Device device = Device::CPU);
        /** @brief Creates a tensor filled with one. */
        static Tensor ones(std::vector<std::size_t> shape,
                           DType dtype = DType::FLOAT32,
                           Device device = Device::CPU);
        /**
         * @brief Creates a tensor filled with a scalar value.
         * @param value Value converted to the requested dtype.
         */
        static Tensor full(std::vector<std::size_t> shape, Scalar value,
                           DType dtype = DType::FLOAT32,
                           Device device = Device::CPU);
        /**
         * @brief Creates a tensor with values sampled uniformly from `[0, 1)`.
         * @param shape Number of elements along each axis.
         * @param dtype Floating-point element type (`FLOAT32` or `FLOAT64`).
         * @param device Storage device.
         * @param requires_grad Whether the returned leaf tensor requires
         *                      gradients.
         * @throws std::invalid_argument If @p dtype is not a supported
         *         floating-point type or @p device is invalid/unavailable.
         */
        static Tensor rand(std::vector<std::size_t> shape,
                           DType dtype = DType::FLOAT32,
                           Device device = Device::CPU,
                           bool requires_grad = false);
        /**
         * @brief Creates a tensor with values sampled from `N(0, 1)`.
         * @param shape Number of elements along each axis.
         * @param dtype Floating-point element type (`FLOAT32` or `FLOAT64`).
         * @param device Storage device.
         * @param requires_grad Whether the returned leaf tensor requires
         *                      gradients.
         * @throws std::invalid_argument If @p dtype is not a supported
         *         floating-point type or @p device is invalid/unavailable.
         */
        static Tensor randn(std::vector<std::size_t> shape,
                            DType dtype = DType::FLOAT32,
                            Device device = Device::CPU,
                            bool requires_grad = false);

        /**
         * @brief Concatenates tensors along an existing dimension.
         * @return Result of @ref lighter::cat.
         */
        static Tensor cat(const std::vector<Tensor>& tensors,
                          std::ptrdiff_t dim = 0);
        /**
         * @brief Concatenates tensors along a new dimension.
         * @return Result of @ref lighter::stack.
         */
        static Tensor stack(const std::vector<Tensor>& tensors,
                            std::ptrdiff_t dim = 0);

        /**
         * @brief Creates an uninitialized tensor matching another tensor's
         *        shape.
         * @param tensor Supplies the shape and default dtype and device.
         * @param dtype Optional dtype override; defaults to @p tensor's dtype.
         * @param device Optional device override; defaults to @p tensor's
         *               device.
         */
        static Tensor empty_like(const Tensor& tensor,
                                 std::optional<DType> dtype = std::nullopt,
                                 std::optional<Device> device = std::nullopt);
        /**
         * @brief Creates a zero-filled tensor matching another tensor's shape.
         * @param tensor Supplies the shape and default dtype and device.
         * @param dtype Optional dtype override; defaults to @p tensor's dtype.
         * @param device Optional device override; defaults to @p tensor's
         *               device.
         */
        static Tensor zeros_like(const Tensor& tensor,
                                 std::optional<DType> dtype = std::nullopt,
                                 std::optional<Device> device = std::nullopt);
        /**
         * @brief Creates a one-filled tensor matching another tensor's shape.
         * @param tensor Supplies the shape and default dtype and device.
         * @param dtype Optional dtype override; defaults to @p tensor's dtype.
         * @param device Optional device override; defaults to @p tensor's
         *               device.
         */
        static Tensor ones_like(const Tensor& tensor,
                                std::optional<DType> dtype = std::nullopt,
                                std::optional<Device> device = std::nullopt);
        /**
         * @brief Creates a filled tensor matching another tensor's shape.
         * @param tensor Supplies the shape and default dtype and device.
         * @param value Value converted to the selected dtype.
         * @param dtype Optional dtype override; defaults to @p tensor's dtype.
         * @param device Optional device override; defaults to @p tensor's
         *               device.
         */
        static Tensor full_like(const Tensor& tensor, Scalar value,
                                std::optional<DType> dtype = std::nullopt,
                                std::optional<Device> device = std::nullopt);

        /**
         * @brief Copies the tensor's values into independent storage.
         * @return Result of @ref lighter::copy(const lighter::Tensor&).
         */
        Tensor copy() const;
        /**
         * @brief Copies the tensor to a device.
         * @param device Target device.
         * @return Result of @ref lighter::to(const
         * lighter::Tensor&,lighter::Device).
         */
        Tensor to(Device device) const;
        /**
         * @brief Converts the tensor to a target dtype on the same device.
         * @param dtype Target dtype.
         * @return Result of @ref lighter::to(const
         * lighter::Tensor&,lighter::DType).
         */
        Tensor to(DType dtype) const;
        /**
         * @brief Transfers and converts the tensor to a target device and
         *        dtype.
         * @param device Target device.
         * @param dtype Target dtype.
         * @return Result of @ref lighter::to(const
         * lighter::Tensor&,lighter::Device,lighter::DType).
         */
        Tensor to(Device device, DType dtype) const;

        /**
         * @brief Flattens this tensor to one dimension.
         * @return Result of @ref lighter::flatten(const lighter::Tensor&).
         */
        Tensor flatten() const;
        /**
         * @brief Reverses the order of this tensor's axes without copying
         *        values.
         * @return Result of @ref lighter::T(const lighter::Tensor&).
         */
        Tensor T() const;
        /**
         * @brief Removes axes of size one.
         * @param dim If provided, removes only this axis when its size is one;
         *            negative values count from the end.
         * @return Result of @ref lighter::squeeze(const
         * lighter::Tensor&,std::optional<std::ptrdiff_t>).
         * @throws std::invalid_argument If @p dim is out of range.
         */
        Tensor squeeze(std::optional<std::ptrdiff_t> dim = std::nullopt) const;
        /**
         * @brief Inserts an axis of size one.
         * @param dim Insertion position; negative values count from the end.
         * @return Result of @ref lighter::unsqueeze(const
         * lighter::Tensor&,std::ptrdiff_t).
         * @throws std::invalid_argument If @p dim is out of range.
         */
        Tensor unsqueeze(std::ptrdiff_t dim) const;
        /**
         * @brief Returns a tensor with the same data and element count,
         *        arranged in @p shape.
         * @param shape Target shape, with non-negative dimensions and at most
         *              one `-1`.
         * @return Result of @ref lighter::reshape(const lighter::Tensor&,const
         * std::vector<std::ptrdiff_t>&).
         * @throws std::invalid_argument If @p shape is invalid or incompatible
         *         with this tensor's size.
         * @throws std::overflow_error If the product of dimensions in @p shape
         *         overflows `std::size_t`.
         */
        Tensor reshape(const std::vector<std::ptrdiff_t>& shape) const;

        /**
         * @brief Sums all elements of this tensor into a 0-D scalar tensor.
         * @return Result of @ref lighter::sum(const lighter::Tensor&).
         */
        Tensor sum() const;
        /**
         * @brief Sums elements of this tensor along a single dimension.
         * @param dim Dimension to reduce (supports negative indexing).
         * @param keepdim Whether to retain the reduced dimension with size 1.
         * @return Result of @ref lighter::sum(const
         * lighter::Tensor&,std::ptrdiff_t,bool).
         * @throws std::invalid_argument If @p dim is out of range.
         */
        Tensor sum(std::ptrdiff_t dim, bool keepdim = false) const;
        /**
         * @brief Sums elements of this tensor along multiple dimensions.
         * @param dims Dimensions to reduce (each supports negative indexing).
         * @param keepdim Whether to retain reduced dimensions with size 1.
         * @return Result of @ref lighter::sum(const lighter::Tensor&,const
         * std::vector<std::ptrdiff_t>&,bool).
         * @throws std::invalid_argument If any dimension is out of range or
         *         duplicated.
         */
        Tensor sum(const std::vector<std::ptrdiff_t>& dims,
                   bool keepdim = false) const;

        /**
         * @brief Computes the mean of all elements of this tensor into a 0-D
         *        scalar tensor.
         * @return Result of @ref lighter::mean(const lighter::Tensor&).
         * @throws std::invalid_argument If this tensor is empty.
         */
        Tensor mean() const;
        /**
         * @brief Computes the mean of elements of this tensor along a single
         *        dimension.
         * @param dim Dimension to reduce (supports negative indexing).
         * @param keepdim Whether to retain the reduced dimension with size 1.
         * @return Result of @ref lighter::mean(const
         * lighter::Tensor&,std::ptrdiff_t,bool).
         * @throws std::invalid_argument If @p dim is out of range or the
         *         reduced dimension has size 0.
         */
        Tensor mean(std::ptrdiff_t dim, bool keepdim = false) const;
        /**
         * @brief Computes the mean of elements of this tensor along multiple
         *        dimensions.
         * @param dims Dimensions to reduce (each supports negative indexing).
         * @param keepdim Whether to retain reduced dimensions with size 1.
         * @return Result of @ref lighter::mean(const lighter::Tensor&,const
         * std::vector<std::ptrdiff_t>&,bool).
         * @throws std::invalid_argument If any dimension is out of range,
         *         duplicated, or the reduction contains 0 elements.
         */
        Tensor mean(const std::vector<std::ptrdiff_t>& dims,
                    bool keepdim = false) const;

        /** @brief Returns maximum value across all elements. */
        Tensor amax() const;
        /** @brief Returns maximum values along a single dimension. */
        Tensor amax(std::ptrdiff_t dim, bool keepdim = false) const;
        /** @brief Returns maximum values along multiple dimensions. */
        Tensor amax(const std::vector<std::ptrdiff_t>& dims,
                    bool keepdim = false) const;

        /** @brief Returns minimum value across all elements. */
        Tensor amin() const;
        /** @brief Returns minimum values along a single dimension. */
        Tensor amin(std::ptrdiff_t dim, bool keepdim = false) const;
        /** @brief Returns minimum values along multiple dimensions. */
        Tensor amin(const std::vector<std::ptrdiff_t>& dims,
                    bool keepdim = false) const;

        /** @brief Returns maximum value across all elements (alias of @ref
         * amax). */
        Tensor max() const;
        /** @brief Returns `{values, indices}` along a single dimension. */
        ExtremumResult max(std::ptrdiff_t dim, bool keepdim = false) const;

        /** @brief Returns minimum value across all elements (alias of @ref
         * amin). */
        Tensor min() const;
        /** @brief Returns `{values, indices}` along a single dimension. */
        ExtremumResult min(std::ptrdiff_t dim, bool keepdim = false) const;

        /** @brief Returns flattened `INT64` index of the maximum value. */
        Tensor argmax() const;
        /** @brief Returns `INT64` indices of maximum values along a single
         * dimension. */
        Tensor argmax(std::ptrdiff_t dim, bool keepdim = false) const;

        /** @brief Returns flattened `INT64` index of the minimum value. */
        Tensor argmin() const;
        /** @brief Returns `INT64` indices of minimum values along a single
         * dimension. */
        Tensor argmin(std::ptrdiff_t dim, bool keepdim = false) const;

        /** @brief Returns element-wise absolute value. */
        Tensor abs() const;
        /** @brief Returns element-wise sign (`-1`, `0`, `1`). */
        Tensor sign() const;

        /** @brief Returns element-wise floor. */
        Tensor floor() const;
        /** @brief Returns element-wise ceiling. */
        Tensor ceil() const;
        /** @brief Returns element-wise rounding to nearest integer. */
        Tensor round() const;
        /** @brief Returns element-wise truncation toward zero. */
        Tensor trunc() const;

        /** @brief Returns element-wise natural logarithm. */
        Tensor log() const;
        /** @brief Returns element-wise exponential (`e^x`). */
        Tensor exp() const;
        /** @brief Returns element-wise square root. */
        Tensor sqrt() const;
        /**
         * @brief Raises each element of this tensor to the corresponding
         * element of @p exponent.
         * @param exponent Exponent tensor, broadcastable with this tensor.
         * @return Result of @ref lighter::pow(const lighter::Tensor&,const
         *         lighter::Tensor&).
         * @throws std::invalid_argument If the operands are on different
         *         devices, or their shapes cannot be broadcast together.
         */
        Tensor pow(const Tensor& exponent) const;
        /**
         * @brief Raises each element of this tensor to a scalar exponent.
         * @param exponent Scalar exponent converted to this tensor's dtype.
         * @return Result of @ref lighter::pow(const lighter::Tensor&,double).
         * @throws std::invalid_argument If @p exponent cannot be represented in
         *         this tensor's integer dtype.
         */
        Tensor pow(Scalar exponent) const;

        /** @brief Returns element-wise sine. */
        Tensor sin() const;
        /** @brief Returns element-wise cosine. */
        Tensor cos() const;
        /** @brief Returns element-wise hyperbolic tangent. */
        Tensor tanh() const;

        /**
         * @brief Computes gradients using an implicit gradient of one.
         *
         * This is valid only for a single-element tensor that requires
         * gradients.
         * @throws std::invalid_argument If the tensor does not contain one
         *         element.
         * @throws std::runtime_error If this tensor does not require gradients.
         */
        void backward();
        /**
         * @brief Computes gradients using an explicit upstream gradient.
         * @param gradient Gradient with the same shape, dtype, and device as
         *                 this tensor.
         * @throws std::runtime_error If this tensor does not require gradients.
         * @throws std::invalid_argument If the gradient's shape, dtype, or
         *         device differs.
         */
        void backward(const Tensor& gradient);

        /**
         * @brief Selects tensor elements or creates a view using indices.
         *
         * Each index may be an integer, @ref Slice, or @ref NewAxis. Integer
         * indices remove an axis; omitted trailing axes remain unchanged.
         * Negative integer indices count from the end. The result shares
         * storage with this tensor. A @ref Slice selects elements using its
         * bounds and step.
         * @throws std::out_of_range If an integer index is invalid or too many
         *         indices are supplied.
         * @throws std::invalid_argument If a slice has a zero step.
         *
         * @code{.cpp}
         * Tensor reversed = tensor[Slice{std::nullopt, std::nullopt, -1}];
         * Tensor expanded = tensor[NewAxis{}];
         * @endcode
         */
        /**
         * @brief Computes the matrix product of this tensor and @p other.
         * @param other Right-hand operand.
         * @return Result of @ref lighter::matmul(const lighter::Tensor&,const
         *         lighter::Tensor&).
         */
        Tensor matmul(const Tensor& other) const;
        /**
         * @brief Alias of @ref matmul(const lighter::Tensor&) const.
         * @param other Right-hand operand.
         * @return Result of @ref lighter::matmul(const lighter::Tensor&,const
         *         lighter::Tensor&).
         */
        Tensor mm(const Tensor& other) const;

        /**
         * @brief Gathers values along @p dim using integer indices.
         * @return Result of @ref lighter::gather.
         */
        Tensor gather(std::ptrdiff_t dim, const Tensor& index) const;
        /**
         * @brief Adds values from @p src into this tensor in place along @p dim
         *        at @p index.
         * @return Result of @ref lighter::scatter_add_.
         */
        Tensor& scatter_add_(std::ptrdiff_t dim, const Tensor& index,
                             const Tensor& src);
        /**
         * @brief Out-of-place version of @ref scatter_add_.
         * @return Result of @ref lighter::scatter_add.
         */
        Tensor scatter_add(std::ptrdiff_t dim, const Tensor& index,
                           const Tensor& src) const;

        template <typename... Indices>
        Tensor operator[](Indices&&... indices) const
            requires(sizeof...(Indices) > 0);

        /**
         * @brief Returns the tensor's sole element as a @ref Scalar.
         * @throws std::invalid_argument If the tensor does not contain exactly
         *         one element.
         */
        Scalar item() const;

        /**
         * @brief Returns the tensor's sole element converted to @p ItemType.
         * @tparam ItemType Arithmetic host type to convert the element to.
         * @throws std::invalid_argument If the tensor does not contain exactly
         *         one element.
         */
        template <typename ItemType>
        ItemType item() const
            requires(std::is_arithmetic_v<ItemType>);

        /**
         * @brief Copies all elements of this tensor into a host `std::vector`.
         * @tparam ItemType Host type corresponding to the tensor's dtype.
         * @return Flat vector of length @ref size() in logical row-major order.
         * @throws std::invalid_argument If @p ItemType does not match this
         *         tensor's dtype.
         */
        template <typename ItemType>
        [[nodiscard]] std::vector<ItemType> to_vector() const
            requires requires { dtype::dtype_of_v<ItemType>; };

        [[nodiscard]] std::size_t size() const noexcept
        {
            return metadata_.size;
        }
        /** @brief Returns the tensor's total storage size in bytes. */
        [[nodiscard]] std::size_t bytes() const noexcept
        {
            return metadata_.size * dtype::size(dtype_);
        }
        /** @brief Returns the size of one element in bytes. */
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
        /**
         * @brief Returns the per-axis stride, measured in elements.
         *
         * A stride is the offset between adjacent elements along its axis.
         */
        [[nodiscard]] const std::vector<std::ptrdiff_t>&
        strides() const noexcept
        {
            return metadata_.strides;
        }
        [[nodiscard]] bool is_contiguous() const noexcept
        {
            return metadata_.contiguous;
        }
        /**
         * @brief Returns the first element's offset in storage, measured in
         *        elements.
         *
         * This may be nonzero for a view.
         */
        [[nodiscard]] std::ptrdiff_t storage_offset() const
        {
            return metadata_.storage_offset;
        }
        [[nodiscard]] DType dtype() const noexcept { return dtype_; }
        /**
         * @brief Returns the shared version counter for this tensor's storage.
         *
         * Shallow copies and views share a counter; independent copies have
         * their own counter. The counter is used to detect in-place changes.
         *
         * @code{.cpp}
         * Tensor a = //...
         * a.version(); // 0
         * a += 1;
         * a.version(); // 1
         * @endcode
         */
        [[nodiscard]] std::size_t version() const noexcept;
        /**
         * @brief Reports whether this tensor participates in gradient tracking.
         *
         * A tensor can require gradients without being a leaf if it was
         * produced by a tracked operation.
         */
        [[nodiscard]] bool requires_grad() const noexcept;
        /**
         * @brief Reports whether this tensor is a leaf in the autograd graph.
         *
         * Tensors not produced by tracked operations are leaves.
         */
        [[nodiscard]] bool is_leaf() const noexcept;
        /**
         * @brief Returns the gradient accumulated for this tensor, if any.
         *
         * The result is empty until a gradient has been recorded.
         *
         * @code{.cpp}
         * const auto gradient = tensor.grad();
         * if (gradient.has_value()) {
         *     const auto& gradient_shape = gradient->shape();
         * }
         * @endcode
         */
        [[nodiscard]] std::optional<Tensor> grad() const;
        [[nodiscard]] Device device() const noexcept
        {
            return storage_.device();
        }

        /**
         * @brief Returns the base pointer to the tensor's storage.
         *
         * The pointer addresses the physical storage on the tensor's device,
         * not necessarily the tensor's first logical element.
         *
         * For tensors with a non-zero @ref offset(), the pointer to the first
         * logical element is `data() + offset() * itemsize()`.
         */
        [[nodiscard]] void* data() noexcept { return storage_.data(); }
        /** @brief Const overload of @ref data(). */
        [[nodiscard]] const void* data() const noexcept
        {
            return storage_.data();
        }

    private:
#ifdef LIGHTER_ENABLE_TEST_ACCESS
        friend struct TensorTestAccess;
#endif
        friend struct autograd::detail::AutogradTensorAccess;
        friend struct detail::TensorViewAccess;

        void get_item(void* dst, std::size_t size) const;
        void copy_from_host(const void* source);
        void update_contiguity() noexcept;
        autograd::detail::AutogradMeta& ensure_autograd_meta() const;
        void prepare_operation_result(
            const Tensor& input, bool is_view,
            std::shared_ptr<autograd::detail::AutogradNode> grad_fn = {});

        DType dtype_;
        /** Shape, strides, and storage offset for this tensor. */
        TensorMetadata metadata_;
        std::shared_ptr<autograd::detail::AutogradState> autograd_state_;
        std::shared_ptr<autograd::detail::VersionCounter> version_counter_;
        /** Owns the allocation backing the tensor's data. */
        memory::Storage storage_;
    };
} // namespace lighter

#include "tensor.hxx"
