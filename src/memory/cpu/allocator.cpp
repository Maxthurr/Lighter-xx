#include "allocator.hpp"

#include <new>

namespace lighter::memory::cpu
{
    void* CPUAllocator::allocate(std::size_t size) const
    {
        if (!size)
            return nullptr;

        return ::operator new(size);
    }

    void CPUAllocator::deallocate(void* ptr) const noexcept
    {
        ::operator delete(ptr);
    }
} // namespace lighter::memory::cpu
