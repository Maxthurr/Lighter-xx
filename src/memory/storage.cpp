#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/memory/allocator.hpp>
#include <lighter/memory/storage.hpp>

namespace lighter::memory
{
    Storage::Storage(std::size_t size, DeviceType::Type device_type)
        : size_(size)
        , device_type_(device_type)
    {
        auto& allocator = Allocator::instance(device_type_);
        void* ptr = allocator.allocate(size_);
        ptr_ = std::shared_ptr<void>(ptr, [&allocator](void* p) noexcept {
            allocator.deallocate(p);
        });
    }
} // namespace lighter::memory
