#pragma once

#include "tensor.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/memory/storage.hpp>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace lighter
{
    namespace
    {
        inline std::ptrdiff_t checked_multiply(std::ptrdiff_t lhs,
                                               std::ptrdiff_t rhs,
                                               std::string_view calculation)
        {
            constexpr auto min = std::numeric_limits<std::ptrdiff_t>::min();
            constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max();

            if (lhs > 0)
            {
                if ((rhs > 0 && lhs > max / rhs) ||
                    (rhs < 0 && rhs < min / lhs))
                    throw std::overflow_error(std::format(
                        "Tensor indexing overflow while calculating {}.",
                        calculation));
            }
            else if (lhs < 0)
            {
                if ((rhs > 0 && lhs < min / rhs) ||
                    (rhs < 0 && lhs < max / rhs))
                    throw std::overflow_error(std::format(
                        "Tensor indexing overflow while calculating {}.",
                        calculation));
            }

            return lhs * rhs;
        }

        inline std::ptrdiff_t checked_add(std::ptrdiff_t lhs,
                                          std::ptrdiff_t rhs)
        {
            constexpr auto min = std::numeric_limits<std::ptrdiff_t>::min();
            constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max();

            if ((rhs > 0 && lhs > max - rhs) || (rhs < 0 && lhs < min - rhs))
                throw std::overflow_error(
                    "Tensor indexing overflow while calculating the offset.");

            return lhs + rhs;
        }

        inline std::ptrdiff_t normalize_index(std::ptrdiff_t index,
                                              std::size_t dimension)
        {
            if (dimension > static_cast<std::size_t>(
                                std::numeric_limits<std::ptrdiff_t>::max()))
                throw std::overflow_error(std::format(
                    "Cannot index a dimension of size {}: it exceeds the "
                    "maximum supported size {}.",
                    dimension, std::numeric_limits<std::ptrdiff_t>::max()));

            const auto extent = static_cast<std::ptrdiff_t>(dimension);
            const auto requested_index = index;
            if (index < 0)
                index += extent;

            if (index < 0 || index >= extent)
                throw std::out_of_range(std::format(
                    "Tensor index {} is out of bounds for a dimension of "
                    "size {} (valid indices are {} through {}).",
                    requested_index, dimension, -extent, extent - 1));

            return index;
        }

        template <std::integral IndexType>
        std::ptrdiff_t normalize_index(IndexType index, std::size_t dimension)
        {
            if constexpr (std::same_as<IndexType, bool>)
                return normalize_index(static_cast<std::ptrdiff_t>(index),
                                       dimension);
            else
            {
                if (!std::in_range<std::ptrdiff_t>(index))
                    throw std::out_of_range(std::format(
                        "Tensor index {} cannot be represented as "
                        "ptrdiff_t.",
                        index));

                return normalize_index(static_cast<std::ptrdiff_t>(index),
                                       dimension);
            }
        }

        struct NormalizedSlice
        {
            std::ptrdiff_t start;
            std::size_t length;
        };

        inline NormalizedSlice normalize_slice(const Slice& slice,
                                               std::size_t dimension)
        {
            if (slice.step == 0)
                throw std::invalid_argument(
                    "Slice step cannot be zero; provide a non-zero step.");

            if (dimension > static_cast<std::size_t>(
                                std::numeric_limits<std::ptrdiff_t>::max()))
                throw std::overflow_error(
                    std::format(
                        "Cannot slice a dimension of size {}: it exceeds "
                        "the maximum supported size {}.",
                        dimension,
                        std::numeric_limits<std::ptrdiff_t>::max()));

            const auto extent = static_cast<std::ptrdiff_t>(dimension);
            const auto clamp_bound = [extent](std::ptrdiff_t bound,
                                              std::ptrdiff_t lower,
                                              std::ptrdiff_t upper) {
                if (bound < 0)
                    bound += extent;
                return std::clamp(bound, lower, upper);
            };

            std::ptrdiff_t start;
            std::ptrdiff_t stop;
            if (slice.step > 0)
            {
                start = slice.start ? clamp_bound(*slice.start, 0, extent) : 0;
                stop =
                    slice.stop ? clamp_bound(*slice.stop, 0, extent) : extent;

                if (start >= stop)
                    return {start, 0};

                const auto distance = static_cast<std::uintmax_t>(stop - start);
                const auto step = static_cast<std::uintmax_t>(slice.step);
                return {start,
                        static_cast<std::size_t>(1 + (distance - 1) / step)};
            }

            const auto highest = extent - 1;
            start =
                slice.start ? clamp_bound(*slice.start, -1, highest) : highest;
            stop = slice.stop ? clamp_bound(*slice.stop, -1, highest) : -1;

            if (start <= stop)
                return {start, 0};

            const auto distance = static_cast<std::uintmax_t>(start - stop);
            const auto step =
                static_cast<std::uintmax_t>(-(slice.step + 1)) + 1;
            return {start, static_cast<std::size_t>(1 + (distance - 1) / step)};
        }
    } // namespace

    template <typename... Indices>
    Tensor Tensor::operator[](Indices&&... indices) const
        requires(sizeof...(Indices) > 0)
    {
        Tensor view{*this};

        std::vector<std::size_t> output_shape;
        std::vector<std::ptrdiff_t> output_strides;
        std::size_t axis = 0;
        std::ptrdiff_t offset = view.offset();
        (
            [&](auto&& index) {
                using IndexType = std::remove_cvref_t<decltype(index)>;

                if constexpr (std::integral<IndexType>)
                {
                    const auto normalized_index =
                        normalize_index(index, shape()[axis]);
                    offset =
                        checked_add(
                            offset,
                            checked_multiply(normalized_index, strides()[axis],
                                             "the index offset"));
                    ++axis;
                }
                else if constexpr (std::same_as<IndexType, NewAxis>)
                {
                    const std::ptrdiff_t new_stride =
                        axis < ndim() ?
                            checked_multiply(
                                strides()[axis],
                                static_cast<std::ptrdiff_t>(shape()[axis]),
                                "the new-axis stride") :
                            1;

                    output_shape.push_back(1);
                    output_strides.push_back(new_stride);
                }
                else if constexpr (std::same_as<IndexType, Slice>)
                {
                    const auto normalized =
                        normalize_slice(index, shape()[axis]);
                    output_shape.push_back(normalized.length);
                    output_strides.push_back(
                        checked_multiply(strides()[axis], index.step,
                                         "the slice stride"));
                    if (normalized.length > 0)
                        offset = checked_add(offset,
                                             checked_multiply(normalized.start,
                                                              strides()[axis],
                                                              "the slice "
                                                              "offset"));
                    ++axis;
                }
                else
                {
                    static_assert(std::integral<IndexType> ||
                                      std::same_as<IndexType, NewAxis> ||
                                      std::same_as<IndexType, Slice>,
                                  "Unsupported tensor index type.");
                }
            }(std::forward<Indices>(indices)),
            ...);

        for (; axis < ndim(); ++axis)
        {
            output_shape.push_back(shape()[axis]);
            output_strides.push_back(strides()[axis]);
        }

        view.metadata_.shape = std::move(output_shape);
        view.metadata_.strides = std::move(output_strides);
        view.metadata_.offset = offset;

        view.metadata_.size = 1;
        for (const std::size_t dimension : view.metadata_.shape)
        {
            if (dimension == 0)
            {
                view.metadata_.size = 0;
                break;
            }

            if (view.metadata_.size >
                std::numeric_limits<std::size_t>::max() / dimension)
                throw std::overflow_error(
                    "The indexed tensor's element count exceeds the "
                    "maximum representable size.");

            view.metadata_.size *= dimension;
        }

        return view;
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
