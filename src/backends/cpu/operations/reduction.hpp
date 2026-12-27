#pragma once

#include "backends/cpu/constants.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <cstdint>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/parallel_reduce.h>
#include <vector>

namespace lighter::cpu
{
    namespace
    {
        inline constexpr std::size_t parallel_reduce_max_out_numel = 4096;

        template <typename T, typename Op>
        void per_input_kernel(const T* input, T* output,
                              detail::OffsetCalculator<2> in_offset_calc,
                              std::size_t in_numel, std::size_t out_numel,
                              Op op)
        {
            const tbb::blocked_range<std::size_t> range(
                0, in_numel, constants::binary_elementwise_grain_size);
            const T identity = Op::template identity<T>();

            const std::vector<T> reduced = tbb::parallel_reduce(
                range, std::vector<T>(out_numel, identity),
                [&](const tbb::blocked_range<std::size_t>& subrange,
                    std::vector<T> local) {
                    for (std::size_t in_idx = subrange.begin();
                         in_idx != subrange.end(); ++in_idx)
                    {
                        const auto [out_offset, in_offset] =
                            in_offset_calc(in_idx);
                        local[out_offset] =
                            op(static_cast<T>(local[out_offset]),
                               input[in_offset]);
                    }
                    return local;
                },
                [&](std::vector<T> lhs, const std::vector<T>& rhs) {
                    for (std::size_t i = 0; i < lhs.size(); ++i)
                        lhs[i] =
                            op(static_cast<T>(lhs[i]), static_cast<T>(rhs[i]));
                    return lhs;
                });

            for (std::size_t i = 0; i < out_numel; ++i)
                output[i] = reduced[i];
        }

        template <typename T, typename Op>
        void per_output_kernel(const T* input, T* output,
                               detail::OffsetCalculator<2> out_offset_calc,
                               detail::OffsetCalculator<1> reduce_offset_calc,
                               std::size_t out_numel, std::size_t reduce_numel,
                               Op op)
        {
            const tbb::blocked_range<std::size_t> range(
                0, out_numel, constants::binary_elementwise_grain_size);
            const T identity = Op::template identity<T>();

            tbb::parallel_for(
                range, [&](const tbb::blocked_range<std::size_t>& subrange) {
                    for (std::size_t out_idx = subrange.begin();
                         out_idx != subrange.end(); ++out_idx)
                    {
                        const auto [out_offset, in_base_offset] =
                            out_offset_calc(out_idx);

                        T acc = identity;
                        for (std::size_t r_idx = 0; r_idx < reduce_numel;
                             ++r_idx)
                        {
                            const std::ptrdiff_t in_offset =
                                in_base_offset + reduce_offset_calc(r_idx)[0];
                            acc = op(acc, input[in_offset]);
                        }
                        output[out_offset] = acc;
                    }
                });
        }
    } // namespace

    /** @brief Generic CPU reduction driven by a functor providing
     * `identity<T>()` and `operator()(T, T)`. */
    template <typename T, typename Op>
    void reduce(const T* input, T* output,
                detail::OffsetCalculator<2> in_offset_calc,
                detail::OffsetCalculator<2> out_offset_calc,
                detail::OffsetCalculator<1> reduce_offset_calc,
                std::size_t in_numel, std::size_t out_numel,
                std::size_t reduce_numel, Op op)
    {
        if (out_numel <= parallel_reduce_max_out_numel && in_numel > out_numel)
            per_input_kernel(input, output, in_offset_calc, in_numel, out_numel,
                             op);
        else
            per_output_kernel(input, output, out_offset_calc,
                              reduce_offset_calc, out_numel, reduce_numel, op);
    }

    /** @brief Single-dimension CPU extremum reduction writing
     *         first-occurrence `int64` indices and, when @p WriteValues is
     *         `true`, the extremum values. */
    template <typename T, typename Op, bool WriteValues = true>
    void reduce_with_index(const T* input, T* values, std::int64_t* indices,
                           detail::OffsetCalculator<2> out_offset_calc,
                           detail::OffsetCalculator<1> reduce_offset_calc,
                           std::size_t out_numel, std::size_t reduce_numel,
                           Op op)
    {
        const tbb::blocked_range<std::size_t> range(
            0, out_numel, constants::binary_elementwise_grain_size);

        tbb::parallel_for(range, [&](const tbb::blocked_range<std::size_t>&
                                         subrange) {
            for (std::size_t out_idx = subrange.begin();
                 out_idx != subrange.end(); ++out_idx)
            {
                const auto [out_offset, in_base_offset] =
                    out_offset_calc(out_idx);

                T best_val = input[in_base_offset + reduce_offset_calc(0)[0]];
                std::int64_t best_idx = 0;

                for (std::size_t r_idx = 1; r_idx < reduce_numel; ++r_idx)
                {
                    const T candidate =
                        input[in_base_offset + reduce_offset_calc(r_idx)[0]];
                    if (op.is_better(candidate, best_val))
                    {
                        best_val = candidate;
                        best_idx = static_cast<std::int64_t>(r_idx);
                    }
                }

                if constexpr (WriteValues)
                    values[out_offset] = best_val;
                indices[out_offset] = best_idx;
            }
        });
    }

    /** @brief Scatters `grad` into `output` at `indices` along a single
     *         dimension. */
    template <typename T>
    void scatter_dim_grad(const T* grad, const std::int64_t* indices, T* output,
                          detail::OffsetCalculator<2> out_offset_calc,
                          std::ptrdiff_t dim_stride, std::size_t out_numel)
    {
        const tbb::blocked_range<std::size_t> range(
            0, out_numel, constants::binary_elementwise_grain_size);

        tbb::parallel_for(
            range, [&](const tbb::blocked_range<std::size_t>& subrange) {
                for (std::size_t out_idx = subrange.begin();
                     out_idx != subrange.end(); ++out_idx)
                {
                    const auto [grad_offset, in_base_offset] =
                        out_offset_calc(out_idx);
                    const std::ptrdiff_t idx =
                        static_cast<std::ptrdiff_t>(indices[grad_offset]);
                    output[in_base_offset + idx * dim_stride] =
                        grad[grad_offset];
                }
            });
    }
} // namespace lighter::cpu
