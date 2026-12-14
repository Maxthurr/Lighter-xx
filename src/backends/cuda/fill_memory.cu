#include "cuda_utils.cuh"
#include "fill_memory.cuh"

#include <algorithm>
#include <cstddef>
#include <cuda_runtime.h>
#include <lighter/core/dtype.hpp>

namespace lighter::memory::cuda
{
    namespace
    {
        constexpr unsigned int threads_per_block = 256;
        constexpr std::size_t max_blocks = 65535;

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
            const std::size_t required_blocks =
                count / threads_per_block + (count % threads_per_block != 0);
            const auto blocks = static_cast<unsigned int>(
                std::min(required_blocks, max_blocks));

            fill_kernel<<<blocks, threads_per_block>>>(static_cast<T*>(dst),
                                                       value, count);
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
