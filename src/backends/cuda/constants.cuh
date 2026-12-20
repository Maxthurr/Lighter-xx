#pragma once

namespace lighter::cuda::constants
{
    inline constexpr unsigned int strided_copy_threads_per_block = 128;
    inline constexpr unsigned int fill_memory_threads_per_block = 256;
    inline constexpr unsigned int operation_threads_per_block = 256;
} // namespace lighter::cuda::constants
