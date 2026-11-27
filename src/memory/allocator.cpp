#include "cpu/allocator.hpp"

#include "gpu/allocator.cuh"

#include <lighter/memory/allocator.hpp>

namespace lighter::memory
{
    Allocator& Allocator::instance(DeviceType::Type device_type)
    {
        switch (device_type)
        {
        case DeviceType::CPU:
            return cpu::CPUAllocator::instance();
        case DeviceType::CUDA:
            return cuda::CUDAAllocator::instance();
        default:
            // TODO Error handling
            break;
        }
    }
} // namespace lighter::memory
