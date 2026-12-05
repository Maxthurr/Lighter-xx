#include "zero_memory.hpp"

#include "backends/cpu/zero_memory.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/zero_memory.cuh"
#endif

#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <stdexcept>

namespace lighter::memory
{
    void zero_memory(void* src, Device device, std::size_t bytes)
    {
        switch (device)
        {
        case Device::CPU:
            memory::cpu::zero_memory(src, bytes);
            break;
        case Device::CUDA:
#if defined(LIGHTER_ENABLE_CUDA)
            memory::cuda::zero_memory(src, bytes);
#else
            throw std::invalid_argument(
                "CUDA is not available in this Lighter++ version");
#endif
            break;
        default:
            throw std::invalid_argument("Unkown device type.");
        }
    }
} // namespace lighter::memory
