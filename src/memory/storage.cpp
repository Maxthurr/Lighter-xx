#include "data_transfer.hpp"

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/memory/allocator.hpp>
#include <lighter/memory/storage.hpp>
#include <memory>
#include <utility>

namespace lighter::memory
{
    Storage::Storage(std::size_t size, Device device)
        : size_(size)
        , device_(device)
    {
        auto& allocator = Allocator::instance(device_);
        void* ptr = allocator.allocate(size_);
        ptr_ = std::shared_ptr<void>(ptr, [&allocator](void* p) noexcept {
            allocator.deallocate(p);
        });
    }

    void Storage::swap(Storage& other) noexcept
    {
        std::swap(size_, other.size_);
        std::swap(device_, other.device_);
        ptr_.swap(other.ptr_);
    }

    void Storage::reset() noexcept
    {
        ptr_.reset();
        size_ = 0;
        device_ = Device::CPU;
    }

    Storage Storage::copy(const Storage& other)
    {
        Storage new_storage(other.size_, other.device());
        auto& allocator = Allocator::instance(other.device());
        lighter::memory::transfer_data(other.data(), other.device(),
                                       new_storage.data(), other.device(),
                                       other.size_);
        return new_storage;
    }
} // namespace lighter::memory
