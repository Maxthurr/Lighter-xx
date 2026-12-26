#include <cmath>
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

    auto p = std::make_shared<lighter::Tensor>(std::vector<float>{1.0f, 2.0f},
                                               std::vector<std::size_t>{2},
                                               lighter::Device::CPU, true);
    EXPECT_THROW(lighter::nn::SGD({p}, -0.1), std::invalid_argument);
    EXPECT_THROW(lighter::nn::SGD({p}, 0.1, -0.5), std::invalid_argument);
    EXPECT_THROW(lighter::nn::SGD({p}, 0.1, 0.0, -1e-4), std::invalid_argument);
}

TEST(NNOptimizersTest, SGDStepAndZeroGrad)
{
    // f(x) = 0.5 * sum(x^2) => grad = x
    auto x = std::make_shared<lighter::Tensor>(std::vector<float>{2.0f, -4.0f},
                                               std::vector<std::size_t>{2},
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
    auto x = std::make_shared<lighter::Tensor>(std::vector<float>{2.0f, 0.0f},
                                               std::vector<std::size_t>{2},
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

TEST(NNOptimizersTest, AdamValidatesArguments)
{
    std::vector<std::shared_ptr<lighter::Tensor>> null_params{nullptr};
    EXPECT_THROW(lighter::nn::Adam{null_params}, std::invalid_argument);

    auto p = std::make_shared<lighter::Tensor>(std::vector<float>{1.0f},
                                               std::vector<std::size_t>{1},
                                               lighter::Device::CPU, true);
    EXPECT_THROW(lighter::nn::Adam({p}, -1e-3), std::invalid_argument);
    EXPECT_THROW(lighter::nn::Adam({p}, 1e-3, -0.1), std::invalid_argument);
    EXPECT_THROW(lighter::nn::Adam({p}, 1e-3, 1.0), std::invalid_argument);
    EXPECT_THROW(lighter::nn::Adam({p}, 1e-3, 0.9, -0.1),
                 std::invalid_argument);
    EXPECT_THROW(lighter::nn::Adam({p}, 1e-3, 0.9, 1.0), std::invalid_argument);
    EXPECT_THROW(lighter::nn::Adam({p}, 1e-3, 0.9, 0.999, 0.0),
                 std::invalid_argument);
    EXPECT_THROW(lighter::nn::Adam({p}, 1e-3, 0.9, 0.999, 1e-8, -0.1),
                 std::invalid_argument);
}

TEST(NNOptimizersTest, AdamMatchesFormulaAcrossTwoSteps)
{
    constexpr double lr = 0.1;
    constexpr double beta1 = 0.9;
    constexpr double beta2 = 0.999;
    constexpr double eps = 1e-8;

    auto x = std::make_shared<lighter::Tensor>(std::vector<float>{2.0f, -3.0f},
                                               std::vector<std::size_t>{2},
                                               lighter::Device::CPU, true);
    lighter::nn::Adam opt({x}, lr, beta1, beta2, eps);

    // Reference scalar simulation for f(x) = 0.5 * sum(x^2) => g = x
    std::vector<double> ref{2.0, -3.0};
    std::vector<double> m{0.0, 0.0};
    std::vector<double> v{0.0, 0.0};

    for (int step = 1; step <= 2; ++step)
    {
        (0.5 * (*x * *x)).sum().backward();
        opt.step();
        opt.zero_grad();

        const double bc1 = 1.0 - std::pow(beta1, step);
        const double bc2 = 1.0 - std::pow(beta2, step);
        const auto actual = to_vec(*x);
        for (std::size_t i = 0; i < 2; ++i)
        {
            const double g = ref[i];
            m[i] = beta1 * m[i] + (1.0 - beta1) * g;
            v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
            const double m_hat = m[i] / bc1;
            const double v_hat = v[i] / bc2;
            ref[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
            EXPECT_NEAR(actual[i], static_cast<float>(ref[i]), 1e-5f);
        }
    }

    EXPECT_TRUE(x->requires_grad());
    EXPECT_TRUE(x->is_leaf());
}

TEST(NNOptimizersTest, AdamSkipsParamsWithoutGrad)
{
    auto p_with_grad = std::make_shared<lighter::Tensor>(
        std::vector<float>{2.0f}, std::vector<std::size_t>{1},
        lighter::Device::CPU, true);
    auto p_without_grad = std::make_shared<lighter::Tensor>(
        std::vector<float>{7.0f}, std::vector<std::size_t>{1},
        lighter::Device::CPU, true);
    lighter::nn::Adam opt({p_with_grad, p_without_grad}, 0.1);

    p_with_grad->sum().backward();
    opt.step();

    EXPECT_LT(to_vec(*p_with_grad)[0], 2.0f);
    EXPECT_FLOAT_EQ(to_vec(*p_without_grad)[0], 7.0f);
}

TEST(NNOptimizersTest, AdamWMatchesFormulaAndDiffersFromAdamWithWeightDecay)
{
    constexpr double lr = 0.1;
    constexpr double beta1 = 0.9;
    constexpr double beta2 = 0.999;
    constexpr double eps = 1e-8;
    constexpr double wd = 0.5;

    auto x_adamw = std::make_shared<lighter::Tensor>(
        std::vector<float>{2.0f, -3.0f}, std::vector<std::size_t>{2},
        lighter::Device::CPU, true);
    auto x_adam = std::make_shared<lighter::Tensor>(
        std::vector<float>{2.0f, -3.0f}, std::vector<std::size_t>{2},
        lighter::Device::CPU, true);
    lighter::nn::AdamW opt_adamw({x_adamw}, lr, beta1, beta2, eps, wd);
    lighter::nn::Adam opt_adam({x_adam}, lr, beta1, beta2, eps, wd);

    std::vector<double> ref{2.0, -3.0};
    std::vector<double> m{0.0, 0.0};
    std::vector<double> v{0.0, 0.0};

    for (int step = 1; step <= 2; ++step)
    {
        x_adamw->sum().backward();
        opt_adamw.step();
        opt_adamw.zero_grad();

        x_adam->sum().backward();
        opt_adam.step();
        opt_adam.zero_grad();

        const double bc1 = 1.0 - std::pow(beta1, step);
        const double bc2 = 1.0 - std::pow(beta2, step);
        const auto actual = to_vec(*x_adamw);
        for (std::size_t i = 0; i < 2; ++i)
        {
            ref[i] *= (1.0 - lr * wd);
            constexpr double g = 1.0;
            m[i] = beta1 * m[i] + (1.0 - beta1) * g;
            v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
            ref[i] -= lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + eps);
            EXPECT_NEAR(actual[i], static_cast<float>(ref[i]), 1e-5f);
        }
    }

    // With non-zero weight decay, AdamW and Adam should diverge
    const auto vw = to_vec(*x_adamw);
    const auto va = to_vec(*x_adam);
    EXPECT_NE(vw[0], va[0]);
    EXPECT_NE(vw[1], va[1]);
}
