#include "memory/strided_copy_utils.hpp"
#include "strided_copy.cuh"

#include <algorithm>
#include <cstddef>
#include <cuda_runtime.h>
#include <functional>
#include <lighter/core/dtype.hpp>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>

namespace lighter::memory::cuda
{
    namespace
    {
        void check_cuda_error(cudaError_t error, const char* operation)
        {
            if (error != cudaSuccess)
                throw std::runtime_error(std::string(operation) + ": " +
                                         cudaGetErrorString(error));
        }

        template <class T> T* copy_to_device(std::span<const T> source)
        {
            void* device_memory = nullptr;
            const std::size_t bytes = source.size_bytes();

            cudaError_t error = cudaMalloc(&device_memory, bytes);
            check_cuda_error(error, "Failed to allocate CUDA metadata");

            error = cudaMemcpy(device_memory, source.data(), bytes,
                               cudaMemcpyHostToDevice);
            if (error != cudaSuccess)
            {
                const cudaError_t free_error = cudaFree(device_memory);
                check_cuda_error(free_error,
                                 "Failed to free CUDA metadata after copy "
                                 "failure");
                check_cuda_error(error, "Failed to copy metadata to CUDA");
            }

            return static_cast<T*>(device_memory);
        }

        __device__ std::ptrdiff_t
        get_source_delta(std::size_t chunk_id, const std::size_t* shape,
                         const std::ptrdiff_t* strides,
                         std::size_t chunk_begin_axis)
        {
            std::ptrdiff_t source_delta = 0;
            for (std::size_t axis = chunk_begin_axis; axis > 0; --axis)
            {
                const std::size_t dim = axis - 1;
                const std::size_t coordinate = chunk_id % shape[dim];
                chunk_id /= shape[dim];
                source_delta +=
                    static_cast<std::ptrdiff_t>(coordinate) * strides[dim];
            }

            return source_delta;
        }

        __global__ void
        copy_kernel(const unsigned char* src, unsigned char* dst,
                    const std::size_t* shape, const std::ptrdiff_t* strides,
                    std::size_t numel, std::size_t itemsize,
                    std::size_t chunk_size, std::size_t chunk_begin_axis)
        {
            std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
            const std::size_t grid_stride = blockDim.x * gridDim.x;

            for (; index < numel; index += grid_stride)
            {
                const std::size_t chunk_id = index / chunk_size;
                const std::size_t position_in_chunk = index % chunk_size;
                const std::ptrdiff_t source_element =
                    static_cast<std::ptrdiff_t>(position_in_chunk) +
                    get_source_delta(chunk_id, shape, strides,
                                     chunk_begin_axis);
                const unsigned char* src_element =
                    src +
                    source_element * static_cast<std::ptrdiff_t>(itemsize);

                const std::size_t dst_offset = index * itemsize;
                for (std::size_t i = 0; i < itemsize; ++i)
                    dst[dst_offset + i] = src_element[i];
            }
        }

        struct CopyPlan
        {
            std::size_t numel;
            std::size_t itemsize;
            std::size_t chunk_size;
            std::size_t chunk_begin_axis;
        };

        CopyPlan make_copy_plan(std::span<const std::size_t> shape,
                                std::span<const std::ptrdiff_t> strides,
                                DType dtype)
        {
            const auto chunk_layout =
                detail::get_strided_copy_chunk_layout(shape, strides);
            const std::size_t numel =
                std::reduce(shape.begin(), shape.end(), 1zu,
                            std::multiplies<std::size_t>());

            return {numel, dtype::size(dtype), chunk_layout.size,
                    chunk_layout.begin_axis};
        }

        std::size_t get_block_count(std::size_t numel)
        {
            int device = 0;
            check_cuda_error(cudaGetDevice(&device),
                             "Failed to get CUDA device");

            cudaDeviceProp properties{};
            check_cuda_error(cudaGetDeviceProperties(&properties, device),
                             "Failed to get CUDA device properties");

            const std::size_t max_grid_x =
                static_cast<std::size_t>(properties.maxGridSize[0]);
            const std::size_t required_blocks =
                numel / threads_per_block + (numel % threads_per_block != 0);
            return std::min(required_blocks, max_grid_x);
        }

        void launch_copy_kernel(const void* src, void* dst,
                                std::span<const std::size_t> shape,
                                std::span<const std::ptrdiff_t> strides,
                                std::size_t src_offset, const CopyPlan& plan)
        {
            const std::size_t block_count = get_block_count(plan.numel);
            auto* device_shape = copy_to_device(shape);
            auto* device_strides = copy_to_device(strides);

            const auto* src_offset_bytes =
                static_cast<const unsigned char*>(src) +
                src_offset * plan.itemsize;

            copy_kernel<<<static_cast<unsigned int>(block_count),
                          threads_per_block>>>(
                src_offset_bytes, static_cast<unsigned char*>(dst),
                device_shape, device_strides, plan.numel, plan.itemsize,
                plan.chunk_size, plan.chunk_begin_axis);

            const cudaError_t launch_error = cudaGetLastError();
            const cudaError_t shape_free_error = cudaFree(device_shape);
            const cudaError_t strides_free_error = cudaFree(device_strides);

            check_cuda_error(launch_error,
                             "Failed to launch strided-copy kernel");
            check_cuda_error(shape_free_error,
                             "Failed to free CUDA shape metadata");
            check_cuda_error(strides_free_error,
                             "Failed to free CUDA stride metadata");
        }
    } // namespace

    void strided_copy(const void* src, void* dst,
                      std::span<const std::size_t> shape,
                      std::span<const std::ptrdiff_t> strides,
                      std::size_t src_offset, DType dtype)
    {
        const CopyPlan plan = make_copy_plan(shape, strides, dtype);
        launch_copy_kernel(src, dst, shape, strides, src_offset, plan);
    }
} // namespace lighter::memory::cuda
