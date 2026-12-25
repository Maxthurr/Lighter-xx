/**
 * @file random.hpp
 * @brief Random number generation operations for Tensors.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <vector>

namespace lighter
{
    /**
     * @brief Seeds the global RNG state and resets its block offset to zero.
     * @param seed New 64-bit seed shared by CPU and CUDA random operations.
     */
    void manual_seed(std::uint64_t seed);

    /**
     * @brief Fills @p tensor in place with values sampled uniformly from
     *        `[low, high)`.
     * @param tensor Contiguous floating-point tensor to overwrite.
     * @param low Lower bound of the uniform range (inclusive).
     * @param high Upper bound of the uniform range (exclusive when `low <
     * high`).
     * @return Reference to @p tensor.
     * @throws std::runtime_error If @p tensor is a leaf requiring gradients
     *         while gradient tracking is enabled.
     * @throws std::logic_error If @p tensor is not contiguous.
     * @throws std::invalid_argument If @p tensor does not have a supported
     *         floating-point dtype or if `low > high`.
     */
    Tensor& uniform_(Tensor& tensor, double low = 0.0, double high = 1.0);

    /**
     * @brief Fills @p tensor in place with values sampled from the normal
     *        distribution `N(mean, std^2)`.
     * @param tensor Contiguous floating-point tensor to overwrite.
     * @param mean Mean of the distribution.
     * @param std Standard deviation of the distribution; must be non-negative.
     * @return Reference to @p tensor.
     * @throws std::runtime_error If @p tensor is a leaf requiring gradients
     *         while gradient tracking is enabled.
     * @throws std::logic_error If @p tensor is not contiguous.
     * @throws std::invalid_argument If @p tensor does not have a supported
     *         floating-point dtype or if `std < 0`.
     */
    Tensor& normal_(Tensor& tensor, double mean = 0.0, double std = 1.0);

    /**
     * @brief Returns a tensor filled with values sampled uniformly from
     *        `[0, 1)`.
     * @param shape Output tensor shape.
     * @param dtype Floating-point element type (`FLOAT32` or `FLOAT64`).
     * @param device Target storage device.
     * @param requires_grad Whether the returned leaf tensor requires gradients.
     * @throws std::invalid_argument If @p dtype is not a supported
     *         floating-point type.
     */
    Tensor rand(const std::vector<std::size_t>& shape,
                DType dtype = DType::FLOAT32, Device device = Device::CPU,
                bool requires_grad = false);

    /**
     * @brief Returns a tensor filled with values sampled from the standard
     *        normal distribution `N(0, 1)`.
     * @param shape Output tensor shape.
     * @param dtype Floating-point element type (`FLOAT32` or `FLOAT64`).
     * @param device Target storage device.
     * @param requires_grad Whether the returned leaf tensor requires gradients.
     * @throws std::invalid_argument If @p dtype is not a supported
     *         floating-point type.
     */
    Tensor randn(const std::vector<std::size_t>& shape,
                 DType dtype = DType::FLOAT32, Device device = Device::CPU,
                 bool requires_grad = false);
} // namespace lighter
