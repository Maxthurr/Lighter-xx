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
    /** @brief Result of a single-dimension `max` or `min` reduction. */
    struct ExtremumResult
    {
        /** @brief Reduced extremum values with the input's dtype and device. */
        Tensor values;
        /** @brief First-occurrence `DType::INT64` indices along the reduced
         *         dimension. */
        Tensor indices;
    };
    /**
     * @brief Sums all elements of a tensor into a 0-D scalar tensor.
     * @param input Input tensor.
     * @return A newly allocated 0-D tensor containing the total sum on
     *         @p input's device. Boolean and integral inputs are widened to
     *         `DType::INT64`; floating-point inputs keep their dtype.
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
     * @return A newly allocated 0-D tensor containing the mean on @p input's
     *         device. Integral inputs are promoted to `DType::FLOAT32`;
     *         floating-point inputs keep their dtype.
     * @throws std::invalid_argument If @p input is empty or has dtype
     *         `DType::BOOL`.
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

    /**
     * @brief Computes the maximum value of all elements in a tensor into a 0-D
     *        scalar tensor.
     * @param input Input tensor.
     * @return A newly allocated 0-D tensor containing the maximum with the same
     *         dtype and device as @p input.
     * @throws std::invalid_argument If @p input is empty.
     *
     * Propagates `NaN` for floating-point tensors. On backward, gradients are
     * routed to elements equal to the maximum and split evenly across ties.
     */
    Tensor amax(const Tensor& input);

    /**
     * @brief Computes the maximum of elements along a single dimension.
     * @param input Input tensor.
     * @param dim Dimension to reduce (supports negative indexing).
     * @param keepdim Whether to retain the reduced dimension with size 1.
     * @return A newly allocated tensor with @p dim reduced.
     * @throws std::invalid_argument If @p dim is out of range or the reduced
     *         dimension has size 0.
     *
     * Propagates `NaN` for floating-point tensors. On backward, gradients are
     * routed to elements equal to the maximum and split evenly across ties.
     */
    Tensor amax(const Tensor& input, std::ptrdiff_t dim, bool keepdim = false);

    /**
     * @brief Computes the maximum of elements along multiple dimensions.
     * @param input Input tensor.
     * @param dims Dimensions to reduce (each supports negative indexing).
     * @param keepdim Whether to retain reduced dimensions with size 1.
     * @return A newly allocated tensor with @p dims reduced.
     * @throws std::invalid_argument If any dimension is out of range,
     *         duplicated, or the reduction contains 0 elements.
     *
     * Propagates `NaN` for floating-point tensors. On backward, gradients are
     * routed to elements equal to the maximum and split evenly across ties.
     */
    Tensor amax(const Tensor& input, const std::vector<std::ptrdiff_t>& dims,
                bool keepdim = false);

    /**
     * @brief Computes the minimum value of all elements in a tensor into a 0-D
     *        scalar tensor.
     * @param input Input tensor.
     * @return A newly allocated 0-D tensor containing the minimum with the same
     *         dtype and device as @p input.
     * @throws std::invalid_argument If @p input is empty.
     *
     * Propagates `NaN` for floating-point tensors. On backward, gradients are
     * routed to elements equal to the minimum and split evenly across ties.
     */
    Tensor amin(const Tensor& input);

    /**
     * @brief Computes the minimum of elements along a single dimension.
     * @param input Input tensor.
     * @param dim Dimension to reduce (supports negative indexing).
     * @param keepdim Whether to retain the reduced dimension with size 1.
     * @return A newly allocated tensor with @p dim reduced.
     * @throws std::invalid_argument If @p dim is out of range or the reduced
     *         dimension has size 0.
     *
     * Propagates `NaN` for floating-point tensors. On backward, gradients are
     * routed to elements equal to the minimum and split evenly across ties.
     */
    Tensor amin(const Tensor& input, std::ptrdiff_t dim, bool keepdim = false);

    /**
     * @brief Computes the minimum of elements along multiple dimensions.
     * @param input Input tensor.
     * @param dims Dimensions to reduce (each supports negative indexing).
     * @param keepdim Whether to retain reduced dimensions with size 1.
     * @return A newly allocated tensor with @p dims reduced.
     * @throws std::invalid_argument If any dimension is out of range,
     *         duplicated, or the reduction contains 0 elements.
     *
     * Propagates `NaN` for floating-point tensors. On backward, gradients are
     * routed to elements equal to the minimum and split evenly across ties.
     */
    Tensor amin(const Tensor& input, const std::vector<std::ptrdiff_t>& dims,
                bool keepdim = false);

    /**
     * @brief Computes the maximum value of all elements in a tensor into a 0-D
     *        scalar tensor.
     * @param input Input tensor.
     * @return Result of @ref lighter::amax(const lighter::Tensor&).
     * @throws std::invalid_argument If @p input is empty.
     */
    Tensor max(const Tensor& input);

    /**
     * @brief Computes the maximum values and first-occurrence `INT64` indices
     *        along a single dimension.
     * @param input Input tensor.
     * @param dim Dimension to reduce (supports negative indexing).
     * @param keepdim Whether to retain the reduced dimension with size 1.
     * @return @ref ExtremumResult with `values` keeping @p input's dtype and
     *         `indices` having dtype `DType::INT64`.
     * @throws std::invalid_argument If @p dim is out of range or the reduced
     *         dimension has size 0.
     *
     * Propagates `NaN` for floating-point tensors. On backward, gradients are
     * routed to the first winning index along @p dim.
     */
    ExtremumResult max(const Tensor& input, std::ptrdiff_t dim,
                       bool keepdim = false);

    /**
     * @brief Computes the minimum value of all elements in a tensor into a 0-D
     *        scalar tensor.
     * @param input Input tensor.
     * @return Result of @ref lighter::amin(const lighter::Tensor&).
     * @throws std::invalid_argument If @p input is empty.
     */
    Tensor min(const Tensor& input);

    /**
     * @brief Computes the minimum values and first-occurrence `INT64` indices
     *        along a single dimension.
     * @param input Input tensor.
     * @param dim Dimension to reduce (supports negative indexing).
     * @param keepdim Whether to retain the reduced dimension with size 1.
     * @return @ref ExtremumResult with `values` keeping @p input's dtype and
     *         `indices` having dtype `DType::INT64`.
     * @throws std::invalid_argument If @p dim is out of range or the reduced
     *         dimension has size 0.
     *
     * Propagates `NaN` for floating-point tensors. On backward, gradients are
     * routed to the first winning index along @p dim.
     */
    ExtremumResult min(const Tensor& input, std::ptrdiff_t dim,
                       bool keepdim = false);

    /**
     * @brief Returns the flattened index of the maximum value across all
     *        elements of a tensor.
     * @param input Input tensor.
     * @return A newly allocated 0-D `DType::INT64` tensor on @p input's device
     *         containing the first-occurrence flattened index of the maximum.
     * @throws std::invalid_argument If @p input is empty.
     *
     * Propagates `NaN` for floating-point tensors (returns the index of the
     * first `NaN`). Not differentiable.
     */
    Tensor argmax(const Tensor& input);

    /**
     * @brief Returns the indices of the maximum values along a single
     *        dimension.
     * @param input Input tensor.
     * @param dim Dimension to reduce (supports negative indexing).
     * @param keepdim Whether to retain the reduced dimension with size 1.
     * @return A newly allocated `DType::INT64` tensor on @p input's device
     *         containing the first-occurrence indices along @p dim.
     * @throws std::invalid_argument If @p dim is out of range or the reduced
     *         dimension has size 0.
     *
     * Propagates `NaN` for floating-point tensors (returns the index of the
     * first `NaN`). Not differentiable.
     */
    Tensor argmax(const Tensor& input, std::ptrdiff_t dim,
                  bool keepdim = false);

    /**
     * @brief Returns the flattened index of the minimum value across all
     *        elements of a tensor.
     * @param input Input tensor.
     * @return A newly allocated 0-D `DType::INT64` tensor on @p input's device
     *         containing the first-occurrence flattened index of the minimum.
     * @throws std::invalid_argument If @p input is empty.
     *
     * Propagates `NaN` for floating-point tensors (returns the index of the
     * first `NaN`). Not differentiable.
     */
    Tensor argmin(const Tensor& input);

    /**
     * @brief Returns the indices of the minimum values along a single
     *        dimension.
     * @param input Input tensor.
     * @param dim Dimension to reduce (supports negative indexing).
     * @param keepdim Whether to retain the reduced dimension with size 1.
     * @return A newly allocated `DType::INT64` tensor on @p input's device
     *         containing the first-occurrence indices along @p dim.
     * @throws std::invalid_argument If @p dim is out of range or the reduced
     *         dimension has size 0.
     *
     * Propagates `NaN` for floating-point tensors (returns the index of the
     * first `NaN`). Not differentiable.
     */
    Tensor argmin(const Tensor& input, std::ptrdiff_t dim,
                  bool keepdim = false);
} // namespace lighter
