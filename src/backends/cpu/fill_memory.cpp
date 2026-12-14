#include "fill_memory.hpp"

#include <algorithm>
#include <cstddef>
#include <lighter/core/dtype.hpp>

namespace lighter::memory::cpu
{
    void fill_memory(void* dst, DType dtype, const void* value,
                     std::size_t count)
    {
        dtype::dispatch(dtype, [&]<typename T> {
            std::fill_n(static_cast<T*>(dst), count,
                        *dtype::cast<dtype::dtype_of_v<T>>(value));
        });
    }
} // namespace lighter::memory::cpu
