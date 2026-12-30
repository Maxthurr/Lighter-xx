#pragma once

#include "backends/cpu/operations/binary_elementwise.hpp"

#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>

namespace lighter::detail
{
    template <typename Op, typename OutT = void, bool FloatOnly = false>
    Tensor binary_elementwise(const Tensor& lhs, const Tensor& rhs, Op op);
} // namespace lighter::detail

#include "operations/detail/binary_elementwise.hxx"
