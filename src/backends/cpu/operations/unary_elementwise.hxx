#pragma once

#include "backends/cpu/constants.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>

namespace lighter::cpu
{
    template <typename T, typename Op>
    void unary_elementwise(const T* input, T* output,
                           detail::OffsetCalculator<2> offset_calculator,
                           std::size_t numel, Op op)
    {
        const tbb::blocked_range<std::size_t> range(
            0, numel, constants::unary_elementwise_grain_size);

        tbb::parallel_for(
            range, [&](const tbb::blocked_range<std::size_t>& range) {
                for (auto i = range.begin(); i != range.end(); ++i)
                {
                    // offsets = { result_offset, input_offset }
                    const auto offsets = offset_calculator(i);
                    output[offsets[0]] = op(input[offsets[1]]);
                }
            });
    }
} // namespace lighter::cpu
