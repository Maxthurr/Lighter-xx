#include "cpu/allocator.hpp"

#include "gpu/allocator.cuh"

#include <lighter/core/device.hpp>
#include <lighter/memory/allocator.hpp>

namespace lighter::memory
{
    Allocator& Allocator::instance(Device device)
    {
        switch (device)
        {
        case Device::CPU:
            return cpu::CPUAllocator::instance();
        case Device::CUDA:
            return cuda::CUDAAllocator::instance();
        default:
            throw std::invalid_argument("Invalid device type");
        }
    }
} // namespace lighter::memory
