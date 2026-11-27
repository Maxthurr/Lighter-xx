#pragma once

#include <cstddef>

namespace lighter::memory
{
    class Allocator
    {
    public:
        virtual ~Allocator() = default;

        virtual void* allocate(std::size_t size) = 0;
        virtual void deallocate(void* ptr) noexcept = 0;
    };
} // namespace lighter::memory
