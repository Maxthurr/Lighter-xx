#pragma once

#include "tensor.hpp"

#include <cstddef>
#include <format>
#include <initializer_list>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/memory/storage.hpp>
#include <stdexcept>
#include <vector>

namespace lighter
{
    template <typename T>
    T Tensor::item() const
        requires requires { dtype::dtype_of_v<T>; }
    {
        if (dtype_ != dtype::dtype_of_v<T>)
            throw std::invalid_argument(std::format(
                "Requested type '{}' does not match the tensor's "
                "dtype '{}'",
                dtype::name(dtype_), dtype::name(dtype::dtype_of_v<T>)));

        if (metadata_.size != 1)
            throw std::invalid_argument(
                "Tensor must have exactly one element to call item().");

        T i{};
        get_item(&i, dtype::size(dtype_));
        return i;
    }
} // namespace lighter
