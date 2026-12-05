#include "zero_memory.hpp"

#include <cstddef>
#include <cstring>
#include <memory.h>

namespace lighter::memory::cpu
{
    void zero_memory(void* src, std::size_t bytes)
    {
        std::memset(src, 0, bytes);
    }
} // namespace lighter::memory::cpu
