#pragma once

#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>

namespace lighter::cpu
{
    template <typename T, typename Op>
    void unary_elementwise(const T* input, T* output,
                           detail::OffsetCalculator<2> offset_calculator,
                           std::size_t numel, Op op);
} // namespace lighter::cpu

#include "backends/cpu/operations/unary_elementwise.hxx"
