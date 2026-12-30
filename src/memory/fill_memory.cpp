#include "memory/fill_memory.hpp"

#include "backends/cpu/fill_memory.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/fill_memory.cuh"
#endif

#include <lighter/core/device.hpp>
#include <stdexcept>

namespace lighter::memory
{
    void fill_memory(void* dst, DType dtype, const void* value, Device device,
                     std::size_t count)
    {
        if (count == 0)
            return;

        switch (device)
        {
        case Device::CPU:
            cpu::fill_memory(dst, dtype, value, count);
            return;
        case Device::CUDA:
#if defined(LIGHTER_ENABLE_CUDA)
            cuda::fill_memory(dst, dtype, value, count);
            return;
#else
            throw std::invalid_argument(
                "memory::fill_memory: CUDA is not available in this Lighter++ "
                "version");
#endif
        default:
            throw std::invalid_argument("memory::fill_memory: invalid device");
        }
    }
} // namespace lighter::memory
