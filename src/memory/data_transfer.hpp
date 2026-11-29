#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>

namespace lighter::memory
{
    void transfer_data(const void* src, Device src_device, void* dst,
                       Device dst_device, std::size_t size);
}
