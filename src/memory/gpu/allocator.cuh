#pragma once

#include <lighter/memory/allocator.hpp>

namespace lighter::memory::gpu
{
    class GPUAllocator final : public Allocator
    {
    public:
        GPUAllocator() = default;
        ~GPUAllocator() override = default;

        void* allocate(std::size_t size) override;
        void deallocate(void* ptr) noexcept override;

        static GPUAllocator& instance()
        {
            static GPUAllocator allocator;
            return allocator;
        }
    };
} // namespace lighter::memory::gpu
