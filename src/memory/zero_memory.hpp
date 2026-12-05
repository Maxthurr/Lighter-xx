#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>

namespace lighter::memory
{
    void zero_memory(void* src, Device device, std::size_t bytes);

} // namespace lighter::memory
