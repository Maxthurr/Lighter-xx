#include <cuda_runtime.h>
#include <lighter/backend/cuda/availability.hpp>

namespace lighter::cuda
{
    [[nodiscard]] bool is_available()
    {
        int count = 0;

        cudaError_t e = cudaGetDeviceCount(&count);
        if (e != cudaSuccess)
        {
            cudaGetLastError(); // Reset error state
            return false;
        }

        return count > 0;
    }
} // namespace lighter::cuda
