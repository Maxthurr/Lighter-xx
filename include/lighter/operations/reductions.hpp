/**
 * @file reductions.hpp
 * @brief Reduction operations on Tensors.
 */

#pragma once

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <vector>

namespace lighter
{
    /**
     * @brief Sums all elements of a tensor into a 0-D scalar tensor.
     * @param input Input tensor.
     * @return A newly allocated 0-D tensor containing the total sum with the
     *         same dtype and device as @p input.
     */
    Tensor sum(const Tensor& input);

    /**
     * @brief Sums elements of a tensor along a single dimension.
     * @param input Input tensor.
     * @param dim Dimension to reduce (supports negative indexing).
     * @param keepdim Whether to retain the reduced dimension with size 1.
     * @return A newly allocated tensor with @p dim reduced.
     * @throws std::invalid_argument If @p dim is out of range.
     */
    Tensor sum(const Tensor& input, std::ptrdiff_t dim, bool keepdim = false);

    /**
     * @brief Sums elements of a tensor along multiple dimensions.
     * @param input Input tensor.
     * @param dims Dimensions to reduce (each supports negative indexing).
     * @param keepdim Whether to retain reduced dimensions with size 1.
     * @return A newly allocated tensor with @p dims reduced.
     * @throws std::invalid_argument If any dimension is out of range or
     *         duplicated.
     */
    Tensor sum(const Tensor& input, const std::vector<std::ptrdiff_t>& dims,
               bool keepdim = false);

    /**
     * @brief Computes the mean of all elements of a tensor into a 0-D scalar
     *        tensor.
     * @param input Input tensor.
     * @return A newly allocated 0-D tensor containing the mean with the same
     *         dtype and device as @p input.
     * @throws std::invalid_argument If @p input is empty.
     */
    Tensor mean(const Tensor& input);

    /**
     * @brief Computes the mean of elements of a tensor along a single
     *        dimension.
     * @param input Input tensor.
     * @param dim Dimension to reduce (supports negative indexing).
     * @param keepdim Whether to retain the reduced dimension with size 1.
     * @return A newly allocated tensor with @p dim reduced.
     * @throws std::invalid_argument If @p dim is out of range or the reduced
     *         dimension has size 0.
     */
    Tensor mean(const Tensor& input, std::ptrdiff_t dim, bool keepdim = false);

    /**
     * @brief Computes the mean of elements of a tensor along multiple
     *        dimensions.
     * @param input Input tensor.
     * @param dims Dimensions to reduce (each supports negative indexing).
     * @param keepdim Whether to retain reduced dimensions with size 1.
     * @return A newly allocated tensor with @p dims reduced.
     * @throws std::invalid_argument If any dimension is out of range,
     *         duplicated, or the reduction contains 0 elements.
     */
    Tensor mean(const Tensor& input, const std::vector<std::ptrdiff_t>& dims,
                bool keepdim = false);

    /**
     * @brief Sums elements of a tensor so its shape matches @p target_shape.
     *
     * Performs the inverse of broadcasting by summing over any leading
     * dimensions absent from @p target_shape and any aligned dimensions where
     * @p target_shape has size 1.
     *
     * @param input Input tensor.
     * @param target_shape Desired output shape, broadcastable to @p input's
     *        shape.
     * @return A tensor with shape @p target_shape and the same dtype and
     *         device as @p input.
     * @throws std::invalid_argument If @p input's shape cannot be reduced to
     *         @p target_shape.
     */
    Tensor sum_to(const Tensor& input,
                  const std::vector<std::size_t>& target_shape);
} // namespace lighter
