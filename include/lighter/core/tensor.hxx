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
#include <memory>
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
                    throw std::out_of_range(
                        std::format("Tensor index {} cannot be represented as "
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
                throw std::overflow_error(std::format(
                    "Cannot slice a dimension of size {}: it exceeds "
                    "the maximum supported size {}.",
                    dimension, std::numeric_limits<std::ptrdiff_t>::max()));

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

        struct IndexingState
        {
            const std::vector<std::size_t>& input_shape;
            const std::vector<std::ptrdiff_t>& input_strides;
            std::vector<std::size_t>& output_shape;
            std::vector<std::ptrdiff_t>& output_strides;
            std::size_t axis = 0;
            std::ptrdiff_t offset = 0;
        };

        inline void require_index_axis(const IndexingState& state)
        {
            if (state.axis >= state.input_shape.size())
                throw std::out_of_range(std::format(
                    "Too many indices for a tensor with {} dimensions.",
                    state.input_shape.size()));
        }

        template <std::integral IndexType>
        void apply_index(IndexingState& state, IndexType index)
        {
            require_index_axis(state);
            const auto normalized =
                normalize_index(index, state.input_shape[state.axis]);
            state.offset = checked_add(
                state.offset,
                checked_multiply(normalized, state.input_strides[state.axis],
                                 "the index offset"));
            ++state.axis;
        }

        inline void apply_index(IndexingState& state, NewAxis)
        {
            const std::ptrdiff_t new_stride =
                state.axis < state.input_shape.size() ?
                    checked_multiply(state.input_strides[state.axis],
                                     static_cast<std::ptrdiff_t>(
                                         state.input_shape[state.axis]),
                                     "the new-axis stride") :
                    1;

            state.output_shape.push_back(1);
            state.output_strides.push_back(new_stride);
        }

        inline void apply_index(IndexingState& state, const Slice& slice)
        {
            require_index_axis(state);
            const auto normalized =
                normalize_slice(slice, state.input_shape[state.axis]);
            state.output_shape.push_back(normalized.length);
            state.output_strides.push_back(
                checked_multiply(state.input_strides[state.axis], slice.step,
                                 "the slice stride"));

            if (normalized.length > 0)
                state.offset = checked_add(
                    state.offset,
                    checked_multiply(normalized.start,
                                     state.input_strides[state.axis],
                                     "the slice offset"));

            ++state.axis;
        }

        template <typename IndexType>
        inline constexpr bool is_supported_index_v =
            std::integral<std::remove_cvref_t<IndexType>> ||
            std::same_as<std::remove_cvref_t<IndexType>, NewAxis> ||
            std::same_as<std::remove_cvref_t<IndexType>, Slice>;

        template <typename IndexType>
            requires(!is_supported_index_v<IndexType>)
        void apply_index(IndexingState&, IndexType&&)
        {
            static_assert(is_supported_index_v<IndexType>,
                          "Unsupported tensor index type.");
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
        Tensor view{*this};
        // TODO Add corresponding autograd node
        view.prepare_operation_result(*this, true);

        std::vector<std::size_t> output_shape;
        std::vector<std::ptrdiff_t> output_strides;
        IndexingState state{shape(),
                            strides(),
                            output_shape,
                            output_strides,
                            0,
                            static_cast<std::ptrdiff_t>(view.storage_offset())};

        (apply_index(state, indices), ...);

        for (; state.axis < ndim(); ++state.axis)
        {
            output_shape.push_back(shape()[state.axis]);
            output_strides.push_back(strides()[state.axis]);
        }

        view.metadata_.shape = std::move(output_shape);
        view.metadata_.strides = std::move(output_strides);
        view.metadata_.storage_offset = state.offset;
        view.update_contiguity();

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
