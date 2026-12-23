/**
 * @file views.cpp
 * @brief Implementations and internal layout helpers for tensor view and
 *        indexing operations.
 */

#include "autograd/nodes/views.hpp"

#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "memory/strided_copy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <lighter/operations/views.hpp>
#include <limits>
#include <memory>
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
        /**
         * @brief Friend-access bridge for constructing strided tensor views.
         */
        struct TensorViewAccess
        {
            /**
             * @brief Constructs a view sharing @p input's underlying storage
             *        with updated shape, strides, and optional offset/size.
             *
             * Copies @p input's metadata handle, marks the result as a view via
             * `prepare_operation_result(input, true)`, installs the new layout
             * fields, and recomputes the cached contiguity flag.
             *
             * @param input Source tensor whose storage is shared.
             * @param shape Shape of the resulting view.
             * @param strides Strides (in elements, not bytes) of the view.
             * @param storage_offset Optional override for `storage_offset`.
             *                       When `std::nullopt`, inherits @p input's
             *                       offset unchanged.
             * @param size Optional override for total element count. When
             *             `std::nullopt`, inherits @p input's size unchanged.
             * @return A view tensor aliasing @p input's storage.
             */
            static Tensor make_view(
                const Tensor& input, std::vector<std::size_t> shape,
                std::vector<std::ptrdiff_t> strides,
                std::optional<std::ptrdiff_t> storage_offset = std::nullopt,
                std::optional<std::size_t> size = std::nullopt)
            {
                Tensor t{input};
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
        /**
         * @brief Attaches a single-input autograd backward node to @p result
         *        when gradient tracking is active.
         *
         * Returns immediately without invoking @p make_node if grad mode is
         * disabled or if `!input.requires_grad()`.
         *
         * @tparam MakeNode Zero-argument callable returning a
         *         `std::shared_ptr` to an `AutogradNode` subclass.
         * @param result Operation output tensor to attach `grad_fn` to.
         * @param input Forward input tensor whose edge is added at index `0`.
         * @param make_node Factory invoked lazily only when tracking is needed.
         *
         * @note Calls `AutogradTensorAccess::prepare_operation_result()` with
         *       `is_view = false` when recording the node on @p result.
         */
        template <typename MakeNode>
        void attach_unary_grad_fn(Tensor& result, const Tensor& input,
                                  MakeNode make_node)
        {
            if (!autograd::detail::get_grad_enabled() || !input.requires_grad())
                return;

            auto grad_fn = make_node();
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(input));
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                result, input, false, std::move(grad_fn));
        }

        /**
         * @brief Multiplies two signed offsets while rejecting
         *        `std::ptrdiff_t` overflow without triggering undefined
         *        behavior.
         *
         * Checks all four sign combinations of (@p lhs, @p rhs) before
         * multiplying.
         *
         * @param lhs Left signed operand.
         * @param rhs Right signed operand.
         * @param calculation Human-readable label included in the error message
         *                    on overflow.
         * @return `lhs * rhs`.
         * @throws std::overflow_error If the mathematical product falls outside
         *                             `[PTRDIFF_MIN, PTRDIFF_MAX]`.
         */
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

        /**
         * @brief Adds two signed offsets while rejecting `std::ptrdiff_t`
         *        overflow without triggering undefined behavior.
         *
         * @param lhs Left signed operand.
         * @param rhs Right signed operand.
         * @return `lhs + rhs`.
         * @throws std::overflow_error If the mathematical sum falls outside
         *                             `[PTRDIFF_MIN, PTRDIFF_MAX]`.
         */
        std::ptrdiff_t checked_add(std::ptrdiff_t lhs, std::ptrdiff_t rhs)
        {
            constexpr auto min = std::numeric_limits<std::ptrdiff_t>::min();
            constexpr auto max = std::numeric_limits<std::ptrdiff_t>::max();

            if ((rhs > 0 && lhs > max - rhs) || (rhs < 0 && lhs < min - rhs))
                throw std::overflow_error(
                    "Tensor indexing overflow while calculating the offset.");

            return lhs + rhs;
        }

        /**
         * @brief Converts a possibly-negative integer index into `[0,
         * dimension)`.
         *
         * Negative indices wrap once from the end of the axis
         * (`index += dimension`).
         *
         * @param index Raw index supplied by the caller.
         * @param dimension Extent of the indexed axis.
         * @return Non-negative index strictly less than @p dimension.
         * @throws std::overflow_error If @p dimension exceeds `PTRDIFF_MAX`
         *                             (cannot be represented safely for signed
         *                             wrapping arithmetic).
         * @throws std::out_of_range If the wrapped index is outside
         *                           `[0, dimension)`.
         */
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

        /**
         * @brief Resolved start offset (in elements along an axis) and element
         *        count produced by @ref normalize_slice().
         */
        struct NormalizedSlice
        {
            /** @brief First selected index along the axis (valid if length >
             * 0). */
            std::ptrdiff_t start;

            /** @brief Number of elements selected by the slice. */
            std::size_t length;
        };

        /**
         * @brief Normalizes a Python-style half-open `[start, stop)` slice with
         *        arbitrary non-zero step against an axis of size @p dimension.
         *
         * Boundary clamping follows Python slicing rules:
         * - **Positive step (`step > 0`)**: omitted `start`/`stop` default to
         *   `0` and `extent`; both are clamped to `[0, extent]`. The slice is
         *   empty when `start >= stop`.
         * - **Negative step (`step < 0`)**: omitted `start`/`stop` default to
         *   `extent - 1` and `-1`; both are clamped to `[-1, extent - 1]`. The
         *   slice is empty when `start <= stop`.
         *
         * ```text
         * // extent = 5
         * // Slice{nullopt, nullopt, -1} -> start = 4, stop = -1, length = 5
         * //   selects indices: 4, 3, 2, 1, 0
         * // Slice{2, 2, 1}               -> start = 2, stop = 2,  length = 0
         * ```
         *
         * @note Uses `std::uintmax_t` for the distance and computes the
         *       magnitude of negative steps as
         *       `static_cast<std::uintmax_t>(-(slice.step + 1)) + 1` to avoid
         *       signed overflow when `slice.step == PTRDIFF_MIN`.
         * @note For empty slices, the returned `start` is clamped and may equal
         *       `extent` or `-1`; callers must check `length > 0` before
         *       folding `start * stride` into a storage offset.
         *
         * @param slice Raw slice descriptor.
         * @param dimension Extent of the sliced axis.
         * @return Resolved `(start, length)` pair.
         * @throws std::invalid_argument If `slice.step == 0`.
         * @throws std::overflow_error If @p dimension exceeds `PTRDIFF_MAX`.
         */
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

        /**
         * @brief Cursor state threaded through `apply_index` visitors while
         *        translating a sequence of `TensorIndex` entries into view
         *        metadata.
         */
        struct IndexingState
        {
            /** @brief Input tensor shape. */
            const std::vector<std::size_t>& input_shape;
            /** @brief Input tensor strides (in elements). */
            const std::vector<std::ptrdiff_t>& input_strides;
            /** @brief Accumulated output view shape. */
            std::vector<std::size_t>& output_shape;
            /** @brief Accumulated output view strides (in elements). */
            std::vector<std::ptrdiff_t>& output_strides;
            /** @brief Next unconsumed axis in @ref input_shape. */
            std::size_t axis = 0;
            /** @brief Accumulated storage offset (in elements). */
            std::ptrdiff_t offset = 0;
        };

        /**
         * @brief Ensures at least one input axis remains to consume.
         * @param state Current indexing cursor.
         * @throws std::out_of_range If `state.axis >=
         * state.input_shape.size()`.
         */
        void require_index_axis(const IndexingState& state)
        {
            if (state.axis >= state.input_shape.size())
                throw std::out_of_range(std::format(
                    "Too many indices for a tensor with {} dimensions.",
                    state.input_shape.size()));
        }

        /**
         * @brief Applies an integer index: collapses the current axis by
         *        folding `normalized * stride` into `state.offset`.
         *
         * Consumes one input axis and emits no output axis.
         */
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

        /**
         * @brief Applies `NewAxis`: inserts a size-1 output axis without
         *        consuming an input axis.
         *
         * When positioned before an existing input axis, assigns the stride
         * `input_strides[axis] * input_shape[axis]` (the span of one slice
         * along that axis). When appended past the last input axis, assigns
         * stride `1`.
         */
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

        /**
         * @brief Applies a `Slice`: consumes one input axis and emits one
         *        output axis with stride `input_strides[axis] * slice.step`.
         *
         * @note `state.offset` is adjusted only when `normalized.length > 0`
         *       because an empty slice's clamped `start` can lie outside the
         *       axis bounds (e.g., `extent` or `-1`).
         */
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
        /**
         * @brief Finds the outermost axis from which @p tensor can be flattened
         *        into a single stride without copying.
         *
         * Trailing size-1 dimensions are ignored first because they do not
         * affect element spacing in memory. The function then walks backward
         * tracking `expected_stride = prev_stride * shape[dim + 1]` and returns
         * `dim + 1` at the first non-singleton axis whose stride breaks the
         * contiguous chain.
         *
         * @param tensor Tensor to inspect.
         * @return `0` if the entire tensor can be flattened as a zero-copy view
         *         (including 0-D or all-singleton tensors); otherwise the index
         *         of the first axis after the contiguity break.
         */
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

        /**
         * @brief Multiplies two `std::size_t` extents while rejecting unsigned
         *        overflow.
         *
         * @param lhs Left extent.
         * @param rhs Right extent (returns `0` safely when zero).
         * @return `lhs * rhs`.
         * @throws std::overflow_error If the product overflows `std::size_t`.
         */
        std::size_t checked_size_multiply(std::size_t lhs, std::size_t rhs)
        {
            if (rhs != 0 && lhs > std::numeric_limits<std::size_t>::max() / rhs)
                throw std::overflow_error(
                    "Reshape target element count overflows size_t");
            return lhs * rhs;
        }

        /**
         * @brief Validates a user-supplied reshape target and resolves at most
         *        one `-1` inferred dimension.
         *
         * @param input_size Total element count of the source tensor.
         * @param shape Requested shape (entries must be `>= 0` or `-1`).
         * @return Concrete non-negative target shape whose product equals
         *         @p input_size.
         * @throws std::invalid_argument If @p shape contains more than one
         *         `-1`, a value `< -1`, a `-1` combined with any `0` (ambiguous
         *         inference), or an element count incompatible with
         *         @p input_size.
         * @throws std::overflow_error If multiplying the known dimensions
         *         overflows `std::size_t`.
         */
        std::vector<std::size_t>
        resolve_reshape_target(std::size_t input_size,
                               const std::vector<std::ptrdiff_t>& shape)
        {
            std::vector<std::size_t> target;
            target.reserve(shape.size());

            std::optional<std::size_t> inferred_axis;
            std::size_t known_product = 1;
            bool has_zero = false;

            for (std::size_t i = 0; i < shape.size(); ++i)
            {
                const std::ptrdiff_t dim = shape[i];
                if (dim == -1)
                {
                    if (inferred_axis.has_value())
                        throw std::invalid_argument(
                            "Only one dimension can be inferred (-1) in "
                            "reshape");
                    inferred_axis = i;
                    target.push_back(0);
                    continue;
                }
                if (dim < -1)
                    throw std::invalid_argument(
                        "Reshape dimensions must be non-negative or -1");

                const auto size = static_cast<std::size_t>(dim);
                target.push_back(size);
                has_zero = has_zero || (size == 0);
                if (!has_zero)
                    known_product = checked_size_multiply(known_product, size);
            }

            if (inferred_axis.has_value())
            {
                if (has_zero)
                    throw std::invalid_argument(
                        "Cannot infer reshape dimension (-1) alongside a "
                        "zero-sized dimension");
                if (input_size % known_product != 0)
                    throw std::invalid_argument(std::format(
                        "Cannot reshape tensor of {} elements into requested "
                        "shape",
                        input_size));

                target[*inferred_axis] = input_size / known_product;
                return target;
            }

            const std::size_t total = has_zero ? 0 : known_product;
            if (total != input_size)
                throw std::invalid_argument(std::format(
                    "Cannot reshape tensor of {} elements into shape of {} "
                    "elements",
                    input_size, total));

            return target;
        }

        /**
         * @brief Computes standard row-major (C-contiguous) strides for
         *        @p shape.
         *
         * @note When an axis has size `0`, the running stride is **not**
         *       multiplied by `0`, preventing all outer axes from collapsing to
         *       stride `0`.
         *
         * @param shape Target tensor shape.
         * @return Stride vector of length `shape.size()`.
         */
        std::vector<std::ptrdiff_t>
        make_contiguous_strides(const std::vector<std::size_t>& shape)
        {
            std::vector<std::ptrdiff_t> strides(shape.size(), 1);
            std::ptrdiff_t stride = 1;
            for (std::size_t i = shape.size(); i > 0; --i)
            {
                const std::size_t axis = i - 1;
                strides[axis] = stride;
                if (shape[axis] != 0)
                    stride *= static_cast<std::ptrdiff_t>(shape[axis]);
            }
            return strides;
        }

        /**
         * @brief A maximal group of adjacent non-singleton dimensions that form
         *        one contiguous strided block in memory.
         */
        struct StrideChunk
        {
            /** @brief Product of the merged dimension sizes. */
            std::size_t size;
            /** @brief Innermost stride shared by consecutive elements. */
            std::ptrdiff_t stride;
        };

        /**
         * @brief Collapses a tensor's layout right-to-left into maximal
         *        contiguous @ref StrideChunk blocks.
         *
         * Size-1 axes are skipped because they contribute no stride constraint.
         * An outer axis merges into the current chunk iff
         * `stride == chunk.stride * chunk.size`.
         *
         * ```text
         * // shape = (2, 3, 4), strides = (12, 4, 1)  -> [{24, 1}]
         * // shape = (2, 3, 4), strides = (24, 4, 1)  -> [{12, 1}, {2, 24}]
         * ```
         *
         * @param input Source tensor whose shape and strides are analyzed.
         * @return Chunks ordered from innermost (rightmost) to outermost.
         */
        std::vector<StrideChunk> collapse_contiguous_chunks(const Tensor& input)
        {
            std::vector<StrideChunk> chunks;
            for (std::size_t i = input.ndim(); i > 0; --i)
            {
                const std::size_t axis = i - 1;
                const std::size_t dim = input.shape()[axis];
                if (dim == 1)
                    continue;

                const std::ptrdiff_t stride = input.strides()[axis];
                const bool merges = !chunks.empty() &&
                                    stride == chunks.back().stride *
                                                  static_cast<std::ptrdiff_t>(
                                                      chunks.back().size);
                if (merges)
                    chunks.back().size *= dim;
                else
                    chunks.push_back({dim, stride});
            }
            return chunks;
        }

        /**
         * @brief Assigns strides for one input @ref StrideChunk across a
         *        suffix of target axes ending at @p remaining.
         *
         * Consumes target axes from right to left until their product reaches
         * `chunk.size`, assigning geometrically increasing strides starting at
         * `chunk.stride`. Size-1 target axes receive the current stride without
         * changing the accumulated element count.
         *
         * @param target Concrete target shape.
         * @param strides Output stride vector being populated in place.
         * @param remaining Index one past the next unassigned target axis;
         *                  decremented as axes are consumed.
         * @param chunk Contiguous input block that must align exactly with a
         *              boundary in @p target.
         * @return The next outer stride (`chunk.stride * chunk.size`) on exact
         *         alignment, or `std::nullopt` if the target dimensions
         *         overshoot `chunk.size` (a copy is required).
         */
        std::optional<std::ptrdiff_t>
        fill_chunk_strides(const std::vector<std::size_t>& target,
                           std::vector<std::ptrdiff_t>& strides,
                           std::size_t& remaining, const StrideChunk& chunk)
        {
            std::size_t accumulated = 1;
            std::ptrdiff_t stride = chunk.stride;

            while (remaining > 0 && accumulated < chunk.size)
            {
                const std::size_t axis = --remaining;
                strides[axis] = stride;
                if (target[axis] != 1)
                {
                    accumulated *= target[axis];
                    stride *= static_cast<std::ptrdiff_t>(target[axis]);
                }
            }

            if (accumulated != chunk.size)
                return std::nullopt;
            return stride;
        }

        /**
         * @brief Computes view strides for reshaping @p input to @p target
         *        without copying, if the memory layout permits.
         *
         * Fast-paths empty and contiguous tensors to
         * @ref make_contiguous_strides(). For non-contiguous tensors, collapses
         * @p input into contiguous blocks via @ref collapse_contiguous_chunks()
         * and checks whether @p target partitions every block cleanly along
         * dimension boundaries via @ref fill_chunk_strides(). Any trailing or
         * intermediate size-1 target axes inherit the preceding stride without
         * consuming a chunk.
         *
         * @param input Source tensor.
         * @param target Validated target shape with the same element count.
         * @return Stride vector for a zero-copy view, or `std::nullopt` if
         *         `reshape()` must materialize a contiguous copy.
         */
        std::optional<std::vector<std::ptrdiff_t>>
        compute_reshape_view_strides(const Tensor& input,
                                     const std::vector<std::size_t>& target)
        {
            if (input.size() == 0 || input.is_contiguous())
                return make_contiguous_strides(target);
            if (target.empty())
                return std::vector<std::ptrdiff_t>{};

            const auto chunks = collapse_contiguous_chunks(input);
            std::vector<std::ptrdiff_t> strides(target.size(), 1);
            std::size_t chunk_idx = 0;
            std::size_t remaining = target.size();
            std::ptrdiff_t prev_stride = 1;

            while (remaining > 0)
            {
                if (target[remaining - 1] == 1)
                {
                    strides[--remaining] = prev_stride;
                    continue;
                }
                if (chunk_idx >= chunks.size())
                    return std::nullopt;

                const auto next_stride = fill_chunk_strides(
                    target, strides, remaining, chunks[chunk_idx++]);
                if (!next_stride.has_value())
                    return std::nullopt;
                prev_stride = *next_stride;
            }

            if (chunk_idx != chunks.size())
                return std::nullopt;
            return strides;
        }
    } // namespace

    Tensor flatten(const Tensor& input)
    {
        Tensor result = [&] {
            const bool makes_copy = get_last_flattenable_dim(input) != 0;
            if (makes_copy)
            {
                Tensor t{{input.size()}, input.dtype(), input.device()};

                autograd::detail::AutogradTensorAccess::
                    prepare_operation_result(t, input, false);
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
        }();

        attach_unary_grad_fn(result, input, [&input] {
            return std::make_shared<autograd::detail::FlattenBackward>(
                input.shape());
        });
        return result;
    }

    Tensor T(const Tensor& input)
    {
        std::vector<std::size_t> new_shape = input.shape();
        std::vector<std::ptrdiff_t> new_strides = input.strides();
        std::reverse(new_shape.begin(), new_shape.end());
        std::reverse(new_strides.begin(), new_strides.end());

        Tensor result = detail::TensorViewAccess::make_view(
            input, std::move(new_shape), std::move(new_strides));

        attach_unary_grad_fn(result, input, [] {
            return std::make_shared<autograd::detail::TransposeBackward>();
        });
        return result;
    }

    Tensor squeeze(const Tensor& input, std::optional<std::ptrdiff_t> dim)
    {
        Tensor result = [&] {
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

            return detail::TensorViewAccess::make_view(
                input, std::move(new_shape), std::move(new_strides));
        }();

        attach_unary_grad_fn(result, input, [&input] {
            return std::make_shared<autograd::detail::SqueezeBackward>(
                input.shape());
        });
        return result;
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

        Tensor result = detail::TensorViewAccess::make_view(
            input, std::move(new_shape), std::move(new_strides));

        attach_unary_grad_fn(result, input, [dim] {
            return std::make_shared<autograd::detail::UnsqueezeBackward>(dim);
        });
        return result;
    }

    Tensor reshape(const Tensor& input,
                   const std::vector<std::ptrdiff_t>& shape)
    {
        std::vector<std::size_t> target_shape =
            resolve_reshape_target(input.size(), shape);

        Tensor result = [&] {
            if (auto view_strides =
                    compute_reshape_view_strides(input, target_shape))
                return detail::TensorViewAccess::make_view(
                    input, std::move(target_shape), std::move(*view_strides));

            Tensor copy{std::move(target_shape), input.dtype(), input.device()};
            memory::strided_copy(input.data(), copy.data(), input.shape(),
                                 input.strides(), input.storage_offset(),
                                 input.dtype(), input.device());
            return copy;
        }();

        attach_unary_grad_fn(result, input, [&] {
            return std::make_shared<autograd::detail::ReshapeBackward>(
                input.shape());
        });
        return result;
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

            Tensor result = TensorViewAccess::make_view(
                input, std::move(output_shape), std::move(output_strides),
                state.offset, size);

            attach_unary_grad_fn(result, input, [&] {
                return std::make_shared<autograd::detail::IndexBackward>(
                    input.shape(),
                    std::vector<TensorIndex>(indices.begin(), indices.end()));
            });
            return result;
        }
    } // namespace detail

    Tensor Tensor::flatten() const
    {
        return lighter::flatten(*this);
    }

    Tensor Tensor::T() const
    {
        return lighter::T(*this);
    }

    Tensor Tensor::squeeze(std::optional<std::ptrdiff_t> dim) const
    {
        return lighter::squeeze(*this, dim);
    }

    Tensor Tensor::unsqueeze(std::ptrdiff_t dim) const
    {
        return lighter::unsqueeze(*this, dim);
    }

    Tensor Tensor::reshape(const std::vector<std::ptrdiff_t>& shape) const
    {
        return lighter::reshape(*this, shape);
    }
} // namespace lighter
