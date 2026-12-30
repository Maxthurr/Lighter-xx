#include "backends/cpu/allocator.hpp"

#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/allocator.cuh"
#endif

#include <lighter/core/device.hpp>
#include <lighter/memory/allocator.hpp>
#include <stdexcept>

namespace lighter::memory
{
    Allocator& Allocator::instance(Device device)
    {
        switch (device)
        {
        case Device::CPU:
            return cpu::CPUAllocator::instance();
        case Device::CUDA:
#if defined(LIGHTER_ENABLE_CUDA)
            return cuda::CUDAAllocator::instance();
#else
            throw std::runtime_error(
                "memory::allocate: CUDA support is not enabled");
#endif
        default:
            throw std::invalid_argument(
                "memory::allocate: invalid device type");
        }
    }
} // namespace lighter::memory
