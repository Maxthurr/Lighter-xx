#include "autograd/autograd_tensor_access.hpp"
#include "memory/strided_copy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <lighter/operations/views.hpp>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace lighter
{
    namespace detail
    {
        struct TensorViewAccess
        {
            static Tensor make_view(
                const Tensor& input, std::vector<std::size_t> shape,
                std::vector<std::ptrdiff_t> strides,
                std::optional<std::ptrdiff_t> storage_offset = std::nullopt,
                std::optional<std::size_t> size = std::nullopt)
            {
                Tensor t{input};
                // TODO Add corresponding autograd node
                t.prepare_operation_result(input, true);
                t.metadata_.shape = std::move(shape);
                t.metadata_.strides = std::move(strides);
                if (storage_offset.has_value())
                    t.metadata_.storage_offset = *storage_offset;
                if (size.has_value())
                    t.metadata_.size = *size;
                t.update_contiguity();
                return t;
            }
        };
    } // namespace detail

    namespace
    {
        std::ptrdiff_t checked_multiply(std::ptrdiff_t lhs, std::ptrdiff_t rhs,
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

        std::ptrdiff_t checked_add(std::ptrdiff_t lhs, std::ptrdiff_t rhs)
        {
            constexpr auto min = std::numeric_limits<std::ptrdiff_t>::min();
            constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max();

            if ((rhs > 0 && lhs > max - rhs) || (rhs < 0 && lhs < min - rhs))
                throw std::overflow_error(
                    "Tensor indexing overflow while calculating the offset.");

            return lhs + rhs;
        }

        std::ptrdiff_t normalize_index(std::ptrdiff_t index,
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

        struct NormalizedSlice
        {
            std::ptrdiff_t start;
            std::size_t length;
        };

        NormalizedSlice normalize_slice(const Slice& slice,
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

        void require_index_axis(const IndexingState& state)
        {
            if (state.axis >= state.input_shape.size())
                throw std::out_of_range(std::format(
                    "Too many indices for a tensor with {} dimensions.",
                    state.input_shape.size()));
        }

        void apply_index(IndexingState& state, std::ptrdiff_t index)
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

        void apply_index(IndexingState& state, NewAxis)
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

        void apply_index(IndexingState& state, const Slice& slice)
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

    Tensor flatten(const Tensor& input)
    {
        const bool makes_copy = get_last_flattenable_dim(input) != 0;
        if (makes_copy)
        {
            Tensor t{{input.size()}, input.dtype(), input.device()};
            // TODO Add corresponding autograd node
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                t, input, false);
            memory::strided_copy(input.data(), t.data(), input.shape(),
                                 input.strides(), input.storage_offset(),
                                 input.dtype(), input.device());
            return t;
        }

        // Compute flattened view stride
        std::ptrdiff_t flattened_stride = 1;
        for (std::size_t i = input.shape().size(); i > 0; --i)
        {
            const std::size_t dim = i - 1;
            if (input.shape()[dim] != 1)
            {
                flattened_stride = input.strides()[dim];
                break;
            }
        }

        return detail::TensorViewAccess::make_view(input, {input.size()},
                                                   {flattened_stride});
    }

    Tensor T(const Tensor& input)
    {
        std::vector<std::size_t> new_shape = input.shape();
        std::vector<std::ptrdiff_t> new_strides = input.strides();
        std::reverse(new_shape.begin(), new_shape.end());
        std::reverse(new_strides.begin(), new_strides.end());

        return detail::TensorViewAccess::make_view(input, std::move(new_shape),
                                                   std::move(new_strides));
    }

    Tensor squeeze(const Tensor& input, std::optional<std::ptrdiff_t> dim)
    {
        if (dim.has_value())
        {
            std::ptrdiff_t d = dim.value();
            const auto ndims = static_cast<std::ptrdiff_t>(input.ndim());
            if (d < 0)
                d += ndims;

            if (d < 0 || d >= ndims)
                throw std::invalid_argument("Index out of bounds");

            std::vector<std::size_t> new_shape = input.shape();
            std::vector<std::ptrdiff_t> new_strides = input.strides();
            if (new_shape[d] == 1)
            {
                new_shape.erase(new_shape.begin() + d);
                new_strides.erase(new_strides.begin() + d);
            }

            return detail::TensorViewAccess::make_view(
                input, std::move(new_shape), std::move(new_strides));
        }

        std::vector<std::size_t> new_shape;
        std::vector<std::ptrdiff_t> new_strides;

        for (std::size_t i = 0; i < input.ndim(); ++i)
        {
            const auto d = input.shape()[i];
            if (d != 1)
            {
                new_shape.push_back(d);
                new_strides.push_back(input.strides()[i]);
            }
        }

        return detail::TensorViewAccess::make_view(input, std::move(new_shape),
                                                   std::move(new_strides));
    }

    Tensor unsqueeze(const Tensor& input, std::ptrdiff_t dim)
    {
        const auto ndims = static_cast<std::ptrdiff_t>(input.ndim());
        if (dim < 0)
            dim += ndims + 1;

        if (dim < 0 || dim > ndims)
            throw std::invalid_argument("Index out of bounds");

        const auto stride =
            dim < ndims ? checked_multiply(
                              input.strides()[dim],
                              static_cast<std::ptrdiff_t>(input.shape()[dim]),
                              "the unsqueeze stride") :
                          1;

        std::vector<std::size_t> new_shape = input.shape();
        std::vector<std::ptrdiff_t> new_strides = input.strides();
        new_shape.emplace(new_shape.begin() + dim, 1);
        new_strides.emplace(new_strides.begin() + dim, stride);

        return detail::TensorViewAccess::make_view(input, std::move(new_shape),
                                                   std::move(new_strides));
    }

    namespace detail
    {
        Tensor index_tensor(const Tensor& input,
                            std::span<const TensorIndex> indices)
        {
            std::vector<std::size_t> output_shape;
            std::vector<std::ptrdiff_t> output_strides;
            IndexingState state{
                input.shape(),
                input.strides(),
                output_shape,
                output_strides,
                0,
                static_cast<std::ptrdiff_t>(input.storage_offset())};

            for (const auto& index : indices)
                std::visit(
                    [&](const auto& idx) {
                        apply_index(state, idx);
                    },
                    index);

            for (; state.axis < input.ndim(); ++state.axis)
            {
                output_shape.push_back(input.shape()[state.axis]);
                output_strides.push_back(input.strides()[state.axis]);
            }

            std::size_t size = 1;
            for (const std::size_t dimension : output_shape)
            {
                if (dimension == 0)
                {
                    size = 0;
                    break;
                }

                if (size > std::numeric_limits<std::size_t>::max() / dimension)
                    throw std::overflow_error(
                        "The indexed tensor's element count exceeds the "
                        "maximum representable size.");

                size *= dimension;
            }

            return TensorViewAccess::make_view(input, std::move(output_shape),
                                               std::move(output_strides),
                                               state.offset, size);
        }
    } // namespace detail
} // namespace lighter
