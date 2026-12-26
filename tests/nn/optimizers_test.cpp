#include <gtest/gtest.h>
#include <lighter/core/device.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/optimizers.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/reductions.hpp>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{
    std::vector<float> to_vec(const lighter::Tensor& t)
    {
        const auto* ptr = static_cast<const float*>(t.data());
        return std::vector<float>(ptr, ptr + t.size());
    }
} // namespace

TEST(NNOptimizersTest, SGDValidatesArguments)
{
    std::vector<std::shared_ptr<lighter::Tensor>> null_params{nullptr};
    EXPECT_THROW(lighter::nn::SGD(null_params, 0.1), std::invalid_argument);

    auto p = std::make_shared<lighter::Tensor>(
        std::vector<float>{1.0f, 2.0f}, std::vector<std::size_t>{2},
        lighter::Device::CPU, true);
    EXPECT_THROW(lighter::nn::SGD({p}, -0.1), std::invalid_argument);
    EXPECT_THROW(lighter::nn::SGD({p}, 0.1, -0.5), std::invalid_argument);
    EXPECT_THROW(lighter::nn::SGD({p}, 0.1, 0.0, -1e-4), std::invalid_argument);
}

TEST(NNOptimizersTest, SGDStepAndZeroGrad)
{
    // f(x) = 0.5 * sum(x^2) => grad = x
    auto x = std::make_shared<lighter::Tensor>(
        std::vector<float>{2.0f, -4.0f}, std::vector<std::size_t>{2},
        lighter::Device::CPU, true);
    lighter::nn::SGD opt({x}, 0.25);

    auto loss = (0.5 * (*x * *x)).sum();
    loss.backward();
    ASSERT_TRUE(x->grad().has_value());

    opt.step();
    const auto vals = to_vec(*x);
    EXPECT_FLOAT_EQ(vals[0], 1.5f);
    EXPECT_FLOAT_EQ(vals[1], -3.0f);
    EXPECT_TRUE(x->requires_grad());
    EXPECT_TRUE(x->is_leaf());

    opt.zero_grad();
    EXPECT_FALSE(x->grad().has_value());
}

TEST(NNOptimizersTest, SGDWithMomentumAndWeightDecay)
{
    // Use constant grad = {1, 1} from sum(x)
    auto x = std::make_shared<lighter::Tensor>(
        std::vector<float>{2.0f, 0.0f}, std::vector<std::size_t>{2},
        lighter::Device::CPU, true);
    lighter::nn::SGD opt({x}, /*lr=*/0.1, /*momentum=*/0.9,
                         /*weight_decay=*/0.5);

    // Step 1: d_p = {1 + 0.5*2, 1 + 0.5*0} = {2, 1}
    //         b_1 = {2, 1}
    //         x_1 = {2 - 0.2, 0 - 0.1} = {1.8, -0.1}
    x->sum().backward();
    opt.step();
    opt.zero_grad();

    auto v1 = to_vec(*x);
    EXPECT_NEAR(v1[0], 1.8f, 1e-6f);
    EXPECT_NEAR(v1[1], -0.1f, 1e-6f);

    // Step 2: d_p = {1 + 0.5*1.8, 1 + 0.5*(-0.1)} = {1.9, 0.95}
    //         b_2 = 0.9 * {2, 1} + {1.9, 0.95} = {3.7, 1.85}
    //         x_2 = {1.8 - 0.37, -0.1 - 0.185} = {1.43, -0.285}
    x->sum().backward();
    opt.step();
    opt.zero_grad();

    auto v2 = to_vec(*x);
    EXPECT_NEAR(v2[0], 1.43f, 1e-6f);
    EXPECT_NEAR(v2[1], -0.285f, 1e-6f);
}

TEST(NNOptimizersTest, SGDSkipsParamsWithoutGrad)
{
    auto p_with_grad = std::make_shared<lighter::Tensor>(
        std::vector<float>{1.0f}, std::vector<std::size_t>{1},
        lighter::Device::CPU, true);
    auto p_without_grad = std::make_shared<lighter::Tensor>(
        std::vector<float>{5.0f}, std::vector<std::size_t>{1},
        lighter::Device::CPU, true);
    lighter::nn::SGD opt({p_with_grad, p_without_grad}, 0.5);

    p_with_grad->sum().backward();
    opt.step();

    EXPECT_FLOAT_EQ(to_vec(*p_with_grad)[0], 0.5f);
    EXPECT_FLOAT_EQ(to_vec(*p_without_grad)[0], 5.0f);
}
