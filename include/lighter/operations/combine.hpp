/**
 * @file combine.hpp
 * @brief Operations for combining multiple tensors (`cat`, `stack`).
 */

#pragma once

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <vector>

namespace lighter
{
    /**
     * @brief Concatenates tensors along an existing dimension.
     * @param tensors Non-empty list of tensors sharing the same dtype,
     *                device, rank, and shape on every dimension except @p dim.
     * @param dim Dimension along which to concatenate (supports negative
     *            indexing; defaults to `0`).
     * @return Newly allocated contiguous tensor containing the concatenated
     *         elements.
     * @throws std::invalid_argument If @p tensors is empty, any tensor is 0-D,
     *         @p dim is out of range, or dtypes/devices/shapes are
     *         incompatible.
     */
    Tensor cat(const std::vector<Tensor>& tensors, std::ptrdiff_t dim = 0);

    /**
     * @brief Concatenates tensors along a new dimension.
     * @param tensors Non-empty list of tensors sharing the same shape, dtype,
     *                and device.
     * @param dim Position of the new dimension in `[-(rank + 1), rank]`
     *            (defaults to `0`).
     * @return Newly allocated contiguous tensor with rank `rank + 1`.
     * @throws std::invalid_argument If @p tensors is empty, @p dim is out of
     *         range, or dtypes/devices/shapes do not match.
     */
    Tensor stack(const std::vector<Tensor>& tensors, std::ptrdiff_t dim = 0);
} // namespace lighter
