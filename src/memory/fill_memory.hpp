#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>

namespace lighter::memory
{
    void fill_memory(void* dst, DType dtype, const void* value, Device device,
                     std::size_t count);
} // namespace lighter::memory
