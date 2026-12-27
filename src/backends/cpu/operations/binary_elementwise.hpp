#pragma once

#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>

namespace lighter::cpu
{
    template <typename T, typename Op, typename OutT = T>
    void binary_elementwise(const T* lhs, const T* rhs, OutT* output,
                            detail::OffsetCalculator<3> offset_calculator,
                            std::size_t numel, Op op);
} // namespace lighter::cpu

#include "backends/cpu/operations/binary_elementwise.hxx"
