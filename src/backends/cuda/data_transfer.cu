#include "memory/data_transfer.hpp"

#include <cstddef>
#include <cuda_runtime.h>
#include <cstring>
#include <lighter/core/device.hpp>

namespace lighter::memory
{
    void transfer_data(void* src, Device src_device, void* dst, Device dst_device, std::size_t size)
    {
        if (!size)
            return;

        if (src_device == Device::CPU && dst_device == Device::CPU)
        {
            std::memcpy(dst, src, size);
            return;
        }

        cudaError_t e = cudaMemcpy(dst, src, size, cudaMemcpyDefault);
        if (e != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(e));
    }
} // namespace lighter::memory
