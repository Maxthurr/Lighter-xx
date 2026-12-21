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

        template <typename IndexType>
        inline constexpr bool is_supported_index_v =
            std::integral<std::remove_cvref_t<IndexType>> ||
            std::same_as<std::remove_cvref_t<IndexType>, NewAxis> ||
            std::same_as<std::remove_cvref_t<IndexType>, Slice>;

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

        inline detail::TensorIndex to_tensor_index(NewAxis axis)
        {
            return axis;
        }

        inline detail::TensorIndex to_tensor_index(const Slice& slice)
        {
            return slice;
        }

        template <typename IndexType>
            requires(!is_supported_index_v<IndexType>)
        detail::TensorIndex to_tensor_index(IndexType&&)
        {
            static_assert(is_supported_index_v<IndexType>,
                          "Unsupported tensor index type.");
            return std::ptrdiff_t{0};
        }
    } // namespace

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

    template <typename... Indices>
    Tensor Tensor::operator[](Indices&&... indices) const
        requires(sizeof...(Indices) > 0)
    {
        std::array<detail::TensorIndex, sizeof...(Indices)> index_list{
            to_tensor_index(std::forward<Indices>(indices))...};
        return detail::index_tensor(*this, index_list);
    }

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
} // namespace lighter
