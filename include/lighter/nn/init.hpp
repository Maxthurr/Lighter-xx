/**
 * @file init.hpp
 * @brief Weight initialization functions for `lighter::nn`.
 *
 * All in-place initializers execute under @ref NoGrad so initialized parameters
 * remain leaf tensors even when `requires_grad` is already enabled.
 */

#pragma once

#include <cstddef>
#include <lighter/core/tensor.hpp>

namespace lighter::nn::init
{
    /** @brief Selects whether Kaiming init scales by `fan_in` or `fan_out`. */
    enum class FanMode
    {
        FAN_IN,
        FAN_OUT,
    };

    /** @brief Activation function used to compute Kaiming/Xavier gain. */
    enum class Nonlinearity
    {
        LINEAR,
        SIGMOID,
        TANH,
        RELU,
        LEAKY_RELU,
    };

    /** @brief Input and output fan counts computed from a weight tensor. */
    struct Fan
    {
        std::size_t in;
        std::size_t out;
    };

    /**
     * @brief Computes `(fan_in, fan_out)` for a tensor of rank >= 2.
     * @param tensor Weight tensor with shape `{out, in}` or `{out, in, k...}`.
     * @return @ref Fan containing `in` and `out`.
     * @throws std::invalid_argument If `tensor.ndim() < 2`.
     */
    [[nodiscard]] Fan calculate_fan_in_and_fan_out(const Tensor& tensor);

    /**
     * @brief Returns the recommended variance-preserving gain factor.
     * @param nonlinearity Activation function.
     * @param param Negative slope used when @p nonlinearity is `LEAKY_RELU`.
     * @return Gain multiplier.
     * @throws std::invalid_argument If @p nonlinearity is invalid.
     */
    [[nodiscard]] double calculate_gain(Nonlinearity nonlinearity,
                                        double param = 0.01);

    /**
     * @brief Fills @p tensor in place with a constant value under @ref NoGrad.
     * @param tensor Contiguous tensor to initialize.
     * @param value Scalar value converted to @p tensor's dtype.
     * @return Reference to @p tensor.
     * @throws std::logic_error If @p tensor is not contiguous.
     */
    Tensor& constant_(Tensor& tensor, double value);

    /** @brief Fills @p tensor in place with zeros under @ref NoGrad. */
    Tensor& zeros_(Tensor& tensor);

    /** @brief Fills @p tensor in place with ones under @ref NoGrad. */
    Tensor& ones_(Tensor& tensor);

    /**
     * @brief Fills @p tensor in place with values from `U[low, high)` under
     *        @ref NoGrad.
     */
    Tensor& uniform_(Tensor& tensor, double low = 0.0, double high = 1.0);

    /**
     * @brief Fills @p tensor in place with values from `N(mean, std^2)` under
     *        @ref NoGrad.
     */
    Tensor& normal_(Tensor& tensor, double mean = 0.0, double std = 1.0);

    /**
     * @brief Initializes @p tensor in place with Xavier/Glorot uniform values.
     *
     * \f[
     *   a = \text{gain} \sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}},
     *   \quad W \sim \mathcal{U}(-a, a)
     * \f]
     *
     * @param tensor Floating-point weight tensor of rank >= 2.
     * @param gain Optional scaling factor (defaults to `1.0`).
     * @return Reference to @p tensor.
     */
    Tensor& xavier_uniform_(Tensor& tensor, double gain = 1.0);

    /**
     * @brief Initializes @p tensor in place with Xavier/Glorot normal values.
     *
     * \f[
     *   \sigma = \text{gain} \sqrt{\frac{2}{\text{fan\_in} + \text{fan\_out}}},
     *   \quad W \sim \mathcal{N}(0, \sigma^2)
     * \f]
     *
     * @param tensor Floating-point weight tensor of rank >= 2.
     * @param gain Optional scaling factor (defaults to `1.0`).
     * @return Reference to @p tensor.
     */
    Tensor& xavier_normal_(Tensor& tensor, double gain = 1.0);

    /**
     * @brief Initializes @p tensor in place with Kaiming/He uniform values.
     *
     * \f[
     *   a = \text{gain} \sqrt{\frac{3}{\text{fan}}},
     *   \quad W \sim \mathcal{U}(-a, a)
     * \f]
     *
     * @param tensor Floating-point weight tensor of rank >= 2.
     * @param a Negative slope of the rectifier used after this layer.
     * @param mode Whether to use `FAN_IN` or `FAN_OUT`.
     * @param nonlinearity Activation function used for gain calculation.
     * @return Reference to @p tensor.
     */
    Tensor&
    kaiming_uniform_(Tensor& tensor, double a = 0.0,
                     FanMode mode = FanMode::FAN_IN,
                     Nonlinearity nonlinearity = Nonlinearity::LEAKY_RELU);

    /**
     * @brief Initializes @p tensor in place with Kaiming/He normal values.
     *
     * \f[
     *   \sigma = \frac{\text{gain}}{\sqrt{\text{fan}}},
     *   \quad W \sim \mathcal{N}(0, \sigma^2)
     * \f]
     *
     * @param tensor Floating-point weight tensor of rank >= 2.
     * @param a Negative slope of the rectifier used after this layer.
     * @param mode Whether to use `FAN_IN` or `FAN_OUT`.
     * @param nonlinearity Activation function used for gain calculation.
     * @return Reference to @p tensor.
     */
    Tensor&
    kaiming_normal_(Tensor& tensor, double a = 0.0,
                    FanMode mode = FanMode::FAN_IN,
                    Nonlinearity nonlinearity = Nonlinearity::LEAKY_RELU);
} // namespace lighter::nn::init
