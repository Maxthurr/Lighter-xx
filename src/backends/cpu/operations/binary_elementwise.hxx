#pragma once

#include "backends/cpu/constants.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>

namespace lighter::cpu
{
    template <typename T, typename Op, typename OutT>
    void binary_elementwise(const T* lhs, const T* rhs, OutT* output,
                            detail::OffsetCalculator<3> offset_calculator,
                            std::size_t numel, Op op)
    {
        const tbb::blocked_range<std::size_t> range(
            0, numel, constants::binary_elementwise_grain_size);

        tbb::parallel_for(
            range, [&](const tbb::blocked_range<std::size_t>& range) {
                for (auto i = range.begin(); i != range.end(); ++i)
                {
                    // offsets = { result_offset, lhs_offset, rhs_offset }
                    const auto offsets = offset_calculator(i);
                    output[offsets[0]] = op(lhs[offsets[1]], rhs[offsets[2]]);
                }
            });
    }
} // namespace lighter::cpu
