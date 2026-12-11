#pragma once

#include <cstddef>
#include <memory>

namespace lighter::autograd::detail
{
    class AutogradNode;

    struct Edge
    {
        std::shared_ptr<AutogradNode> grad_fn;
        std::size_t input_number;
    };
} // namespace lighter::autograd::detail
