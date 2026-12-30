#include <lighter/nn/sequential.hpp>
#include <stdexcept>

namespace lighter::nn
{
    Tensor Sequential::forward(const Tensor& input) const
    {
        if (layers_.empty())
            throw std::logic_error(
                "Sequential::forward: cannot call forward on an empty "
                "Sequential module");

        Tensor current = input;
        for (const auto& layer : layers_)
            current = layer->forward(current);
        return current;
    }
} // namespace lighter::nn
