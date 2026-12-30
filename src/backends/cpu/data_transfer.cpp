#include "memory/data_transfer.hpp"

#include <cstring>
#include <stdexcept>

namespace lighter::memory
{
    void transfer_data(const void* src, Device src_device, void* dst,
                       Device dst_device, std::size_t size)
    {
        if (!size)
            return;

        if (src_device != Device::CPU || dst_device != Device::CPU)
            throw std::runtime_error(
                "cpu::copy_memory: CUDA support is not enabled");

        std::memcpy(dst, src, size);
    }
} // namespace lighter::memory
