/**
 * @file transfer.hpp
 * @brief Tensor copy and device transfer operations.
 */

#pragma once

#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>

namespace lighter
{
    /**
     * @brief Copies a tensor's values into independent contiguous storage.
     * @param input Input tensor.
     * @return A newly allocated tensor containing the same values, shape,
     *         dtype, and device as @p input.
     *
     * If @p input is a view, the copy will produce a contiguous @ref Tensor
     * containing only the view's logical elements
     */
    Tensor copy(const Tensor& input);

    /**
     * @brief Transfers a tensor to a target device.
     * @param input Input tensor.
     * @param device Target device.
     * @return If @p input is already on @p device, returns @p input sharing
     *         its existing storage; otherwise returns a newly allocated
     *         contiguous tensor on @p device.
     *
     * If @p input is a view, the copy will produce a contiguous @ref Tensor
     * containing only the view's logical elements
     */
    Tensor to(const Tensor& input, Device device);

    /**
     * @brief Converts a tensor to a target dtype on the same device.
     * @param input Input tensor.
     * @param dtype Target dtype.
     * @return If @p input already has @p dtype, returns @p input sharing its
     *         existing storage; otherwise returns a newly allocated contiguous
     *         tensor with elements cast to @p dtype.
     * @throws std::invalid_argument If either dtype is unsupported (`FLOAT16`)
     *         or invalid.
     */
    Tensor to(const Tensor& input, DType dtype);

    /**
     * @brief Transfers and/or converts a tensor to a target device and dtype.
     * @param input Input tensor.
     * @param device Target device.
     * @param dtype Target dtype.
     * @return If @p input already matches both @p device and @p dtype, returns
     *         @p input sharing its existing storage; otherwise returns a newly
     *         allocated contiguous tensor on @p device with @p dtype.
     * @throws std::invalid_argument If either dtype is unsupported (`FLOAT16`)
     *         or invalid.
     */
    Tensor to(const Tensor& input, Device device, DType dtype);
} // namespace lighter
