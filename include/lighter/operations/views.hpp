/**
 * @file views.hpp
 * @brief View operations on Tensors.
 */

#pragma once

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <optional>

namespace lighter
{
    /**
     * @brief Flattens a tensor to one dimension.
     * @param input Input tensor.
     * @return A 1-D tensor containing the elements of @p input. Returns a view
     *         when the layout permits; otherwise copies the values.
     */
    Tensor flatten(const Tensor& input);

    /**
     * @brief Reverses the order of a tensor's axes without copying values.
     * @param input Input tensor.
     * @return A transposed view of @p input.
     */
    Tensor T(const Tensor& input);

    /**
     * @brief Removes axes of size one.
     * @param input Input tensor.
     * @param dim If provided, removes only this axis when its size is one;
     *            negative values count from the end.
     * @return A view of @p input. An axis not of size one is left unchanged.
     * @throws std::invalid_argument If @p dim is out of range.
     */
    Tensor squeeze(const Tensor& input,
                   std::optional<std::ptrdiff_t> dim = std::nullopt);

    /**
     * @brief Inserts an axis of size one.
     * @param input Input tensor.
     * @param dim Insertion position; negative values count from the end.
     * @return A view of @p input with an additional size-one axis at @p dim.
     * @throws std::invalid_argument If @p dim is out of range.
     */
    Tensor unsqueeze(const Tensor& input, std::ptrdiff_t dim);
} // namespace lighter
