#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace lighter::memory::cuda
{
    void zero_memory(void* src, std::size_t bytes);
} // namespace lighter::memory::cuda
