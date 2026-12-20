#pragma once

#include <lighter/core/tensor.hpp>

namespace lighter::detail
{
    void check_device_dtype(const Tensor& lhs, const Tensor& rhs);
    void check_same_shape(const Tensor& lhs, const Tensor& rhs);
} // namespace lighter::detail
