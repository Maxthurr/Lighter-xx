#include "backends/cpu/strided_copy.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/strided_copy.cuh"
#endif

#include "memory/strided_copy.hpp"

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <span>
#include <stdexcept>

namespace lighter::memory
{
    void strided_copy(const void* src, void* dst,
                      std::span<const std::size_t> shape,
                      std::span<const std::ptrdiff_t> strides,
                      std::size_t src_offset, DType dtype, Device device)
    {
        switch (device)
        {
        case Device::CPU:
            cpu::strided_copy(src, dst, shape, strides, src_offset, dtype);
            return;
        case Device::CUDA:
#if defined(LIGHTER_ENABLE_CUDA)
            cuda::strided_copy(src, dst, shape, strides, src_offset, dtype);
            return;
#else
            throw std::runtime_error(
                "memory::strided_copy: CUDA support is not enabled");
#endif
        default:
            throw std::invalid_argument("memory::strided_copy: invalid device");
        }
    }
} // namespace lighter::memory
