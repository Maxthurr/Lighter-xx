#include "constants.cuh"
#include "fill_memory.cuh"
#include "utils/device_utils.cuh"

#include <cstddef>
#include <cuda_runtime.h>
#include <lighter/core/dtype.hpp>

namespace lighter::memory::cuda
{
    namespace
    {

        template <typename T>
        __global__ void fill_kernel(T* dst, T value, std::size_t count)
        {
            std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t grid_stride = blockDim.x * gridDim.x;

            for (; index < count; index += grid_stride)
                dst[index] = value;
        }

        template <typename T> void fill(void* dst, T value, std::size_t count)
        {
            const auto blocks =
                static_cast<unsigned int>(lighter::cuda::get_block_count(
                    count,
                    lighter::cuda::constants::fill_memory_threads_per_block));

            fill_kernel<<<blocks, lighter::cuda::constants::
                                      fill_memory_threads_per_block>>>(
                static_cast<T*>(dst), value, count);
            lighter::cuda::check_cuda_error(cudaGetLastError(),
                                            "Failed to launch fill kernel");
        }
    } // namespace

    void fill_memory(void* dst, DType dtype, const void* value,
                     std::size_t count)
    {
        if (count == 0)
            return;

        dtype::dispatch(dtype, [&]<typename T> {
            fill<T>(dst, *dtype::cast<dtype::dtype_of_v<T>>(value), count);
        });
    }
} // namespace lighter::memory::cuda
