#include "autograd/autograd_tensor_access.hpp"
#include "autograd/engine/autograd_engine.hpp"
#include "autograd/nodes/binary.hpp"

#include <gtest/gtest.h>
#include <lighter/core/tensor.hpp>
#include <memory>
#include <stdexcept>
#include <vector>

namespace lighter
{
    struct TensorTestAccess
    {
        static void bump_version(const Tensor& tensor)
        {
            tensor.version_counter_->bump();
        }
    };
} // namespace lighter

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

    lighter::Tensor scalar_tensor(float value, bool requires_grad = false)
    {
        return {std::vector<float>{value},
                {1},
                lighter::Device::CPU,
                requires_grad};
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

TEST(AutogradEngineTest, AccumulatesLeafGradientAcrossMultipleBackwardCalls)
{
    lighter::Tensor leaf = scalar_tensor(2.0f, true);

    leaf.backward();
    ASSERT_TRUE(leaf.grad().has_value());
    EXPECT_FLOAT_EQ(leaf.grad()->item<float>(), 1.0f);

    const lighter::Tensor grad = scalar_tensor(3.0f);
    leaf.backward(grad);
    ASSERT_TRUE(leaf.grad().has_value());
    EXPECT_FLOAT_EQ(leaf.grad()->item<float>(), 4.0f);
    EXPECT_FLOAT_EQ(grad.item<float>(), 3.0f);

    const void* owned_grad_data = leaf.grad()->data();
    leaf.backward(grad);
    EXPECT_FLOAT_EQ(leaf.grad()->item<float>(), 7.0f);
    EXPECT_EQ(leaf.grad()->data(), owned_grad_data);
    EXPECT_FLOAT_EQ(grad.item<float>(), 3.0f);
}

TEST(AutogradEngineTest, BinaryNodesAccumulateIntoSharedAndSingleTrackedLeaves)
{
    using lighter::autograd::detail::AddBackward;
    using lighter::autograd::detail::AutogradTensorAccess;
    using lighter::autograd::detail::backward;
    using lighter::autograd::detail::DivBackward;
    using lighter::autograd::detail::MulBackward;
    using lighter::autograd::detail::SubBackward;

    lighter::Tensor x = scalar_tensor(3.0f, true);
    lighter::Tensor y = scalar_tensor(2.0f, false);

    // z = x + x (shared leaf, tests out-of-place engine accumulation)
    auto add_node = std::make_shared<AddBackward>();
    auto acc_x = AutogradTensorAccess::get_or_create_grad_accumulator(x);
    add_node->add_edge({acc_x, 0});
    add_node->add_edge({acc_x, 0});

    const lighter::Tensor initial_grad = scalar_tensor(5.0f);
    backward(add_node, initial_grad);
    ASSERT_TRUE(x.grad().has_value());
    EXPECT_FLOAT_EQ(x.grad()->item<float>(), 10.0f);
    EXPECT_FLOAT_EQ(initial_grad.item<float>(), 5.0f);

    // z = x - y (only lhs requires grad)
    auto sub_node = std::make_shared<SubBackward>();
    sub_node->add_edge({acc_x, 0});
    sub_node->add_edge({nullptr, 0});
    backward(sub_node, scalar_tensor(1.0f));
    EXPECT_FLOAT_EQ(x.grad()->item<float>(), 11.0f);

    // z = x * y (only lhs requires grad -> dx = y * grad)
    auto mul_node = std::make_shared<MulBackward>(x, y);
    mul_node->add_edge({acc_x, 0});
    mul_node->add_edge({nullptr, 0});
    backward(mul_node, scalar_tensor(2.0f));
    EXPECT_FLOAT_EQ(x.grad()->item<float>(), 15.0f);

    // z = y / x (only rhs requires grad -> dx = -grad * y / (x * x))
    lighter::Tensor denom = scalar_tensor(2.0f, true);
    auto acc_denom =
        AutogradTensorAccess::get_or_create_grad_accumulator(denom);
    auto div_node = std::make_shared<DivBackward>(y, denom);
    div_node->add_edge({nullptr, 0});
    div_node->add_edge({acc_denom, 0});
    backward(div_node, scalar_tensor(4.0f));
    ASSERT_TRUE(denom.grad().has_value());
    EXPECT_FLOAT_EQ(denom.grad()->item<float>(), -2.0f);
}

TEST(AutogradEngineTest, DetectsSavedTensorInPlaceModificationDuringBackward)
{
    using lighter::autograd::detail::AutogradTensorAccess;
    using lighter::autograd::detail::backward;
    using lighter::autograd::detail::MulBackward;

    lighter::Tensor x = scalar_tensor(2.0f, true);
    lighter::Tensor y = scalar_tensor(3.0f, false);

    auto mul_node = std::make_shared<MulBackward>(x, y);
    mul_node->add_edge(
        {AutogradTensorAccess::get_or_create_grad_accumulator(x), 0});
    mul_node->add_edge({nullptr, 0});

    lighter::TensorTestAccess::bump_version(y);
    EXPECT_THROW(backward(mul_node, scalar_tensor(1.0f)), std::runtime_error);
}
