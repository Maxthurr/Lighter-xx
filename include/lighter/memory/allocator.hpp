#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>

namespace lighter::memory
{
    class Allocator
    {
    public:
        virtual ~Allocator() = default;

        virtual void* allocate(std::size_t size) const = 0;
        virtual void deallocate(void* ptr) const noexcept = 0;

        static Allocator& instance(Device device);
    };
} // namespace lighter::memory
