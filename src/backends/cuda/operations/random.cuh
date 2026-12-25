#pragma once

#include <cstddef>
#include <cstdint>
#include <lighter/core/dtype.hpp>

namespace lighter::random::cuda
{
    void fill_uniform(void* dst, DType dtype, std::size_t count, double low,
                      double high, std::uint64_t seed, std::uint64_t offset);

    void fill_normal(void* dst, DType dtype, std::size_t count, double mean,
                     double std, std::uint64_t seed, std::uint64_t offset);
} // namespace lighter::random::cuda
