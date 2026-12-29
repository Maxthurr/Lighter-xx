/**
 * @file indexing.hpp
 * @brief Indexing operations on Tensors (`gather`, `one_hot`).
 */

#pragma once

#include <cstddef>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>

namespace lighter
{
    /**
     * @brief Gathers values along an axis specified by @p dim using integer
     *        indices.
     * @param input Source tensor of rank `>= 1`.
     * @param dim Axis along which to index (supports negative indexing).
     * @param index Integral index tensor with the same rank and device as
     *              @p input. Its shape must match @p input's shape on every
     *              axis except @p dim.
     * @return A newly allocated tensor with shape @p index.shape(), @p input's
     *         dtype, and @p input's device.
     * @throws std::invalid_argument If devices differ, @p input is 0-D,
     *         @p index is not integral or has incompatible rank/shape, or
     *         @p dim is out of range.
     * @throws std::out_of_range On CPU if any index is outside
     *         `[0, input.shape()[dim])`.
     */
    Tensor gather(const Tensor& input, std::ptrdiff_t dim, const Tensor& index);

    /**
     * @brief Encodes an integral class-index tensor into one-hot vectors along
     *        a new trailing dimension.
     * @param indices Integral tensor of class indices (promoted to `INT64` if
     *                needed).
     * @param num_classes Size of the new trailing dimension (must be `>= 1`).
     * @param dtype Output dtype (defaults to `DType::INT64`).
     * @return A newly allocated tensor of shape `indices.shape() +
     *         {num_classes}` with dtype @p dtype on @p indices's device.
     * @throws std::invalid_argument If @p indices is not integral,
     *         @p num_classes is 0, or @p dtype is unsupported.
     * @throws std::out_of_range On CPU if any index is outside
     *         `[0, num_classes)`.
     *
     * Not differentiable.
     */
    Tensor one_hot(const Tensor& indices, std::size_t num_classes,
                   DType dtype = DType::INT64);
} // namespace lighter
