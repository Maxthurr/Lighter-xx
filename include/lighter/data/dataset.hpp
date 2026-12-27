#pragma once

#include <cstddef>
#include <lighter/core/tensor.hpp>

namespace lighter::data
{
    struct Sample
    {
        Tensor input;
        Tensor target;
    };

    class Dataset
    {
    public:
        virtual ~Dataset() = default;

        virtual std::size_t size() const = 0;
        virtual Sample get(std::size_t index) const = 0;
    };
} // namespace lighter::data
