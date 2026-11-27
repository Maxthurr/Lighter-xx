#pragma once

#include <lighter/memory/allocator.hpp>

namespace lighter::memory::cuda
{
    class CUDAAllocator final : public Allocator
    {
    public:
        CUDAAllocator() = default;
        ~CUDAAllocator() override = default;

        void* allocate(std::size_t size) override;
        void deallocate(void* ptr) noexcept override;

        static CUDAAllocator& instance()
        {
            static CUDAAllocator allocator;
            return allocator;
        }
    };
} // namespace lighter::memory::cuda
