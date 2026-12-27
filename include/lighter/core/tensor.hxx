/**
 * @file tensor.hxx
 * @brief Template definitions and indexing/host-copy helpers for @ref
 * lighter::Tensor.
 */

#pragma once

#include "tensor.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <format>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/memory/storage.hpp>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace lighter
{
    namespace
    {
        /**
         * @brief Passes a contiguous host pointer to @p source's elements into
         *        @p copy_to_storage.
         *
         * `std::vector<bool>` is bit-packed in C++ and does not provide
         * `.data()`. When `T` is `bool`, this helper materializes a temporary
         * contiguous `bool[]` array, copies the bits into it, and invokes
         * @p copy_to_storage with that buffer. All other element types pass
         * `source.data()` directly with zero extra allocation.
         *
         * @tparam T Element type stored in @p source.
         * @tparam CopyToStorage Callable accepting `const void*`.
         * @param source Host vector whose elements should be copied.
         * @param copy_to_storage Callback performing the actual device/host
         *                        transfer from the contiguous buffer.
         *
         * @note The temporary buffer created for `std::vector<bool>` is only
         *       valid for the duration of the @p copy_to_storage call.
         */
        template <typename T, typename CopyToStorage>
        void vector_to_storage(const std::vector<T>& source,
                               CopyToStorage&& copy_to_storage)
        {
            if constexpr (std::same_as<T, bool>)
            {
                auto contiguous_source =
                    std::make_unique<bool[]>(source.size());
                std::copy(source.begin(), source.end(),
                          contiguous_source.get());
                copy_to_storage(contiguous_source.get());
            }
            else
                copy_to_storage(source.data());
        }

        /**
         * @brief Type trait identifying valid argument types for
         *        `Tensor::operator[]`.
         *
         * Strips cv-qualifiers and references before checking whether
         * @p IndexType is an integral type, @ref NewAxis, or @ref Slice.
         */
        template <typename IndexType>
        inline constexpr bool is_supported_index_v =
            std::integral<std::remove_cvref_t<IndexType>> ||
            std::same_as<std::remove_cvref_t<IndexType>, NewAxis> ||
            std::same_as<std::remove_cvref_t<IndexType>, Slice>;

        /**
         * @brief Converts an integral index argument into
         *        `detail::TensorIndex` (`std::ptrdiff_t`).
         *
         * @tparam IndexType Any type satisfying `std::integral`.
         * @param index Integer index (signed, unsigned, or `bool`).
         * @return Normalized `std::ptrdiff_t` stored in a
         * `detail::TensorIndex`.
         * @throws std::out_of_range If a non-`bool` integer value cannot be
         *                           represented as `std::ptrdiff_t` (for
         *                           example, an unsigned value exceeding
         *                           `PTRDIFF_MAX`).
         *
         * @note `bool` satisfies `std::integral`, so passing `false` or `true`
         *       acts as integer indexing (`0` or `1`) rather than boolean
         *       masking.
         */
        template <std::integral IndexType>
        detail::TensorIndex to_tensor_index(IndexType index)
        {
            if constexpr (std::same_as<IndexType, bool>)
                return static_cast<std::ptrdiff_t>(index);
            else
            {
                if (!std::in_range<std::ptrdiff_t>(index))
                    throw std::out_of_range(
                        std::format("Tensor index {} cannot be represented as "
                                    "ptrdiff_t.",
                                    index));

                return static_cast<std::ptrdiff_t>(index);
            }
        }

        /**
         * @brief Wraps a @ref NewAxis tag into a `detail::TensorIndex`.
         * @param axis Axis-insertion tag.
         * @return Variant holding @p axis.
         */
        inline detail::TensorIndex to_tensor_index(NewAxis axis)
        {
            return axis;
        }

        /**
         * @brief Wraps a @ref Slice descriptor into a `detail::TensorIndex`.
         * @param slice Slice specification.
         * @return Variant holding a copy of @p slice.
         */
        inline detail::TensorIndex to_tensor_index(const Slice& slice)
        {
            return slice;
        }

        /**
         * @brief Fallback overload for unsupported index types that emits a
         *        clear `static_assert` diagnostic.
         *
         * Constrained by `!is_supported_index_v<IndexType>` so invalid calls to
         * `Tensor::operator[]` fail with a direct message instead of verbose
         * overload-resolution errors.
         *
         * @tparam IndexType Unsupported index argument type.
         * @return Never reached; compilation fails via `static_assert`.
         */
        template <typename IndexType>
            requires(!is_supported_index_v<IndexType>)
        detail::TensorIndex to_tensor_index(IndexType&&)
        {
            static_assert(is_supported_index_v<IndexType>,
                          "Unsupported tensor index type.");
            return std::ptrdiff_t{0};
        }
    } // namespace

    /**
     * @tparam DataType Host element type with a defined `dtype::dtype_of_v`.
     * @throws std::invalid_argument If `data.size()` does not equal the total
     *                               number of elements implied by @p shape.
     *
     * @note Allocates storage first via the shape constructor, validates the
     *       element count, and then copies host memory via
     * `vector_to_storage()` (handling `std::vector<bool>` transparently).
     */
    template <typename DataType>
    Tensor::Tensor(std::vector<DataType> data, std::vector<std::size_t> shape,
                   Device device, bool requires_grad)
        requires requires { dtype::dtype_of_v<DataType>; }
        : Tensor(std::move(shape), dtype::dtype_of_v<DataType>, device,
                 requires_grad)
    {
        if (size() != data.size())
            throw std::invalid_argument(
                std::format("Data size does not match given shape, expected {} "
                            "but got {} elements",
                            size(), data.size()));

        vector_to_storage(data, [this](const void* source) {
            copy_from_host(source);
        });
    }

    /**
     * @tparam Indices One or more index argument types (integral, @ref Slice,
     *                 or @ref NewAxis).
     *
     * Converts each argument into a `detail::TensorIndex` inside a stack
     * `std::array` and delegates to `detail::index_tensor()`. Passing an
     * unsupported type triggers a `static_assert` inside
     * `to_tensor_index()`.
     *
     * ```cpp
     * Tensor row = mat[1];
     * Tensor sub = mat[Slice{0, 4, 2}, NewAxis{}, -1];
     * ```
     */
    template <typename... Indices>
    Tensor Tensor::operator[](Indices&&... indices) const
        requires(sizeof...(Indices) > 0)
    {
        std::array<detail::TensorIndex, sizeof...(Indices)> index_list{
            to_tensor_index(std::forward<Indices>(indices))...};
        return detail::index_tensor(*this, index_list);
    }

    /**
     * @tparam ItemType Host scalar type with a defined `dtype::dtype_of_v`.
     * @return The single element copied from the tensor's device storage into
     *         host memory.
     * @throws std::invalid_argument If `ItemType` does not match this tensor's
     *                               runtime @ref dtype() or if
     *                               `metadata_.size != 1`.
     *
     * @note Exact dtype matching is enforced — no implicit numeric conversion
     *       (such as `float` to `double` or `int32_t` to `int64_t`) is
     *       performed.
     */
    template <typename ItemType>
    ItemType Tensor::item() const
        requires requires { dtype::dtype_of_v<ItemType>; }
    {
        if (dtype_ != dtype::dtype_of_v<ItemType>)
            throw std::invalid_argument(std::format(
                "Requested type '{}' does not match the tensor's "
                "dtype '{}'",
                dtype::name(dtype_), dtype::name(dtype::dtype_of_v<ItemType>)));

        if (metadata_.size != 1)
            throw std::invalid_argument(
                "Tensor must have exactly one element to call item().");

        ItemType i{};
        get_item(&i, dtype::size(dtype_));
        return i;
    }

    /**
     * @tparam ItemType Host scalar type with a defined `dtype::dtype_of_v`.
     * @return Vector containing all tensor elements in logical row-major order.
     * @throws std::invalid_argument If `ItemType` does not match this tensor's
     *                               runtime @ref dtype().
     *
     * @note Exact dtype matching is enforced. Automatically transfers CUDA
     *       tensors to CPU and materializes non-contiguous views before
     *       copying.
     */
    template <typename ItemType>
    std::vector<ItemType> Tensor::to_vector() const
        requires requires { dtype::dtype_of_v<ItemType>; }
    {
        if (dtype_ != dtype::dtype_of_v<ItemType>)
            throw std::invalid_argument(std::format(
                "Requested type '{}' does not match the tensor's "
                "dtype '{}'",
                dtype::name(dtype_), dtype::name(dtype::dtype_of_v<ItemType>)));

        if (metadata_.size == 0)
            return {};

        Tensor host = device() == Device::CPU ? *this : to(Device::CPU);
        if (!host.is_contiguous())
            host = host.copy();

        const auto* ptr =
            static_cast<const ItemType*>(host.data()) + host.storage_offset();
        return std::vector<ItemType>(ptr, ptr + host.size());
    }
} // namespace lighter
