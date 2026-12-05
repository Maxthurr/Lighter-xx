#pragma once

#include <cstddef>

namespace lighter::memory::cpu
{
    void zero_memory(void* src, std::size_t bytes);
} // namespace lighter::memory::cpu
