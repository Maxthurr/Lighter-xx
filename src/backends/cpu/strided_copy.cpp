#include "strided_copy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <lighter/core/dtype.hpp>
#include <numeric>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <span>
#include <utility>
#include <vector>

namespace lighter::memory::cpu
{
    namespace
    {
        std::pair<std::size_t, std::size_t>
        get_chunk_size(std::span<const std::size_t> shape,
                       std::span<const std::ptrdiff_t> strides)
        {
            std::size_t chunk_size = 1;
            std::size_t chunk_begin_axis = shape.size();

            std::size_t innermost_axis = shape.size();
            while (innermost_axis > 0 && shape[innermost_axis - 1] == 1)
                --innermost_axis;

            if (innermost_axis > 0)
            {
                --innermost_axis;
                if (strides[innermost_axis] == 1)
                {
                    chunk_size = shape[innermost_axis];
                    chunk_begin_axis = innermost_axis;
                    for (std::size_t i = innermost_axis; i > 0; --i)
                    {
                        const std::size_t axis = i - 1;
                        if (shape[axis] == 1)
                        {
                            chunk_begin_axis = axis;
                            continue;
                        }

                        if (strides[axis] !=
                            static_cast<std::ptrdiff_t>(chunk_size))
                            break;

                        chunk_begin_axis = axis;
                        chunk_size *= shape[axis];
                    }
                }
            }

            return {chunk_size, chunk_begin_axis};
        }

        std::vector<std::size_t>
        get_chunk_coordinates(std::size_t chunk_id,
                              std::span<const std::size_t> outer_shape)
        {
            std::vector<std::size_t> coordinates(outer_shape.size());
            for (std::size_t axis = outer_shape.size(); axis > 0; --axis)
            {
                const std::size_t dim = axis - 1;
                coordinates[dim] = chunk_id % outer_shape[dim];
                chunk_id /= outer_shape[dim];
            }

            return coordinates;
        }

        std::ptrdiff_t
        get_source_delta(std::span<const std::size_t> coordinates,
                         std::span<const std::ptrdiff_t> strides)
        {
            std::ptrdiff_t source_delta = 0;
            for (std::size_t axis = 0; axis < coordinates.size(); ++axis)
                source_delta += static_cast<std::ptrdiff_t>(coordinates[axis]) *
                                strides[axis];

            return source_delta;
        }

        void advance_chunk_coordinates(std::span<std::size_t> coordinates,
                                       std::span<const std::size_t> outer_shape,
                                       std::span<const std::ptrdiff_t> strides,
                                       std::ptrdiff_t& source_delta)
        {
            for (std::size_t axis = coordinates.size(); axis > 0; --axis)
            {
                const std::size_t dim = axis - 1;
                ++coordinates[dim];
                source_delta += strides[dim];

                if (coordinates[dim] < outer_shape[dim])
                    return;

                coordinates[dim] = 0;
                source_delta -= static_cast<std::ptrdiff_t>(outer_shape[dim]) *
                                strides[dim];
            }
        }

        void copy_chunk_range(const std::byte* src, std::byte* dst,
                              std::span<const std::size_t> outer_shape,
                              std::span<const std::ptrdiff_t> outer_strides,
                              std::size_t itemsize, std::size_t chunk_bytes,
                              const tbb::blocked_range<std::size_t>& range)
        {
            auto coordinates =
                get_chunk_coordinates(range.begin(), outer_shape);
            std::ptrdiff_t source_delta =
                get_source_delta(coordinates, outer_strides);

            auto* dst_chunk = dst + range.begin() * chunk_bytes;
            for (std::size_t chunk_id = range.begin(); chunk_id < range.end();
                 ++chunk_id)
            {
                const auto* src_chunk =
                    src + source_delta * static_cast<std::ptrdiff_t>(itemsize);
                std::memcpy(dst_chunk, src_chunk, chunk_bytes);
                dst_chunk += chunk_bytes;

                if (chunk_id + 1 < range.end())
                    advance_chunk_coordinates(coordinates, outer_shape,
                                              outer_strides, source_delta);
            }
        }

        void copy_chunks(const void* src, void* dst,
                         std::span<const std::size_t> shape,
                         std::span<const std::ptrdiff_t> strides,
                         std::size_t src_offset, std::size_t chunk_size,
                         std::size_t chunk_begin_axis, std::size_t itemsize)
        {
            const auto outer_shape = shape.first(chunk_begin_axis);
            const auto outer_strides = strides.first(chunk_begin_axis);

            const std::size_t num_chunks =
                std::reduce(outer_shape.begin(), outer_shape.end(), 1zu,
                            std::multiplies<std::size_t>());
            const std::size_t grain_chunks = std::max<std::size_t>(
                1, (GRAIN_SIZE + chunk_size - 1) / chunk_size);
            const tbb::blocked_range<std::size_t> chunk_range(0, num_chunks,
                                                              grain_chunks);

            const auto* src_bytes =
                static_cast<const std::byte*>(src) + src_offset * itemsize;
            auto* dst_bytes = static_cast<std::byte*>(dst);
            const std::size_t chunk_bytes = chunk_size * itemsize;

            tbb::parallel_for(chunk_range, [&](const auto& range) {
                copy_chunk_range(src_bytes, dst_bytes, outer_shape,
                                 outer_strides, itemsize, chunk_bytes, range);
            });
        }
    } // namespace

    void strided_copy(const void* src, void* dst,
                      std::span<const std::size_t> shape,
                      std::span<const std::ptrdiff_t> strides,
                      std::size_t src_offset, DType dtype)
    {
        const auto [chunk_size, chunk_begin_axis] =
            get_chunk_size(shape, strides);
        copy_chunks(src, dst, shape, strides, src_offset, chunk_size,
                    chunk_begin_axis, dtype::size(dtype));
    }
} // namespace lighter::memory::cpu
