#pragma once

#include <cstddef>
#include <span>

namespace lighter::memory::detail
{
    struct StridedCopyChunkLayout
    {
        std::size_t size;
        std::size_t begin_axis;
    };

    inline StridedCopyChunkLayout
    get_strided_copy_chunk_layout(std::span<const std::size_t> shape,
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
} // namespace lighter::memory::detail
