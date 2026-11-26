#pragma once

#include <lighter/memory/allocator.hpp>

namespace lighter::memory::gpu
{
    class GPUAllocator : public Allocator
    {
    public:
        GPUAllocator() = default;
        ~GPUAllocator() override = default;

        void* allocate(std::size_t size) override;
        void deallocate(void* ptr) noexcept override;
    };
} // namespace lighter::memory::gpu
