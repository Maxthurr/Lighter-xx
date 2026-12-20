#include "autograd/engine/autograd_engine.hpp"

#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>

namespace
{
    class TestNode final : public lighter::autograd::detail::AutogradNode
    {
    public:
        lighter::autograd::detail::Gradients
        backward(const lighter::autograd::detail::Gradients&) override
        {
            return lighter::autograd::detail::Gradients(edges().size());
        }
    };

    std::shared_ptr<lighter::autograd::detail::AutogradNode>
    non_owning(const std::shared_ptr<TestNode>& node)
    {
        return {node.get(), [](lighter::autograd::detail::AutogradNode*) {
                }};
    }
} // namespace

TEST(AutogradEngineTest, RejectsCyclesDuringGraphDiscovery)
{
    using lighter::autograd::detail::backward;

    auto root = std::make_shared<TestNode>();
    auto first = std::make_shared<TestNode>();
    auto second = std::make_shared<TestNode>();

    root->add_edge({non_owning(first), 0});
    first->add_edge({non_owning(second), 0});
    second->add_edge({non_owning(first), 0});

    EXPECT_THROW(backward(root, lighter::Tensor({1})), std::logic_error);
}
