#pragma once

#include <cstddef>
#include <lighter/core/dtype.hpp>

namespace lighter::memory::cuda
{
    void fill_memory(void* dst, DType dtype, const void* value,
                     std::size_t count);
} // namespace lighter::memory::cuda
