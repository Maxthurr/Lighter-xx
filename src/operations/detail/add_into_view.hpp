#pragma once

#include <lighter/core/tensor.hpp>

namespace lighter::ops::detail
{
    void add_into_view(Tensor& dst, const Tensor& src);
} // namespace lighter::ops::detail
