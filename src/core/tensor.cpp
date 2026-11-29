#include <cstddef>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/memory/storage.hpp>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace lighter
{
    namespace
    {
        std::size_t byte_count(const std::vector<std::size_t>& shape,
                               DType dtype)
        {
            std::size_t count = std::reduce(shape.begin(), shape.end(), 1,
                                            std::multiplies<std::size_t>());
            return count * dtype::size(dtype);
        }

        Device validate_device(Device device)
        {
            if (device == Device::CUDA && !cuda::is_available())
                throw std::invalid_argument(
                    "CUDA is unavailable on this device.");
            return device;
        }
    } // namespace

    Tensor::Tensor(const std::vector<std::size_t>& shape, DType dtype,
                   Device device)
        : dtype_(dtype)
        , metadata_()
        , storage_(byte_count(shape, dtype), validate_device(device))
    {
        std::vector<std::ptrdiff_t> strides(shape.size());

        for (std::size_t i = shape.size() - 1; i > 0; --i)
        {
            if (i == shape.size() - 1)
                strides[i] = 1;
            else
                strides[i] =
                    strides[i + 1] * static_cast<std::ptrdiff_t>(shape[i + 1]);
        }
    }
} // namespace lighter
