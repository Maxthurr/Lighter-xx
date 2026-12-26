/**
 * @file linear.hpp
 * @brief Fully connected (affine) linear layer for `lighter::nn`.
 */

#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/module.hpp>
#include <memory>

namespace lighter::nn
{
    /**
     * @brief Applies an affine linear transformation to the incoming data.
     *
     * \f[
     *   y = x W^\top + b
     * \f]
     *
     * Stores `weight` with shape `{out_features, in_features}` and an optional
     * `bias` with shape `{out_features}`. Weights and bias are initialized with
     * PyTorch's defaults: `kaiming_uniform_(weight, sqrt(5))` and
     * `uniform_(bias, -1/sqrt(fan_in), 1/sqrt(fan_in))`. Use @ref weight() and
     * @ref bias() with `lighter::nn::init` to override the initialization.
     */
    class Linear : public Module
    {
    public:
        /**
         * @brief Constructs a `Linear` layer.
         * @param in_features Size of each input sample (must be non-zero).
         * @param out_features Size of each output sample (must be non-zero).
         * @param bias If `true`, adds a learnable bias term (defaults to
         *             `true`).
         * @param dtype Floating-point element type (`FLOAT32` or `FLOAT64`).
         * @param device Target storage device.
         * @throws std::invalid_argument If @p in_features or @p out_features is
         *         zero, or if @p dtype is not a supported floating-point type.
         */
        Linear(std::size_t in_features, std::size_t out_features,
               bool bias = true, DType dtype = DType::FLOAT32,
               Device device = Device::CPU);

        /**
         * @brief Re-initializes the layer's parameters to the default Kaiming
         *        uniform distribution.
         */
        void reset_parameters();

        /**
         * @brief Computes `input @ weight.T() (+ bias)`.
         * @param input Input tensor with shape `(..., in_features)` (rank >=
         *              2).
         * @return Output tensor with shape `(..., out_features)`.
         */
        Tensor forward(const Tensor& input) const;

        /** @brief Returns the input feature dimension. */
        [[nodiscard]] std::size_t in_features() const noexcept
        {
            return in_features_;
        }

        /** @brief Returns the output feature dimension. */
        [[nodiscard]] std::size_t out_features() const noexcept
        {
            return out_features_;
        }

        /**
         * @brief Returns the shared handle to the weight parameter.
         * @return Non-null `std::shared_ptr<Tensor>` of shape
         *         `{out_features, in_features}`.
         */
        [[nodiscard]] std::shared_ptr<Tensor> weight() const noexcept
        {
            return weight_;
        }

        /**
         * @brief Returns the shared handle to the bias parameter, if enabled.
         * @return `std::shared_ptr<Tensor>` of shape `{out_features}`, or
         *         `nullptr` if constructed with `bias = false`.
         */
        [[nodiscard]] std::shared_ptr<Tensor> bias() const noexcept
        {
            return bias_;
        }

    private:
        std::size_t in_features_;
        std::size_t out_features_;
        std::shared_ptr<Tensor> weight_;
        std::shared_ptr<Tensor> bias_;
    };
} // namespace lighter::nn
