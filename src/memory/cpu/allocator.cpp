#include "allocator.hpp"

#include <new>

namespace lighter::memory::cpu
{
    void* CPUAllocator::allocate(std::size_t size)
    {
        if (!size)
            return nullptr;

        return ::operator new(size);
    }

    void CPUAllocator::deallocate(void* ptr) noexcept
    {
        ::operator delete(ptr);
    }
} // namespace lighter::memory::cpu
