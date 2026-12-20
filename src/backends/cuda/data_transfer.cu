#include "memory/data_transfer.hpp"
#include "utils/device_utils.cuh"

#include <cstddef>
#include <cstring>
#include <cuda_runtime.h>
#include <lighter/core/device.hpp>

namespace lighter::memory
{
    void transfer_data(const void* src, Device src_device, void* dst,
                       Device dst_device, std::size_t size)
    {
        if (!size)
            return;

        if (src_device == Device::CPU && dst_device == Device::CPU)
        {
            std::memcpy(dst, src, size);
            return;
        }

        lighter::cuda::check_cuda_error(
            cudaMemcpy(dst, src, size, cudaMemcpyDefault),
            "CUDA data transfer failed");
    }
} // namespace lighter::memory
