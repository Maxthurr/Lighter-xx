#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/init.hpp>
#include <lighter/operations/random.hpp>
#include <stdexcept>
#include <vector>

namespace
{
    namespace init = lighter::nn::init;

    std::vector<float> to_vec(const lighter::Tensor& t)
    {
        const auto* ptr = static_cast<const float*>(t.data());
        return std::vector<float>(ptr, ptr + t.size());
    }

    double compute_std(const std::vector<float>& vals)
    {
        double sum = 0.0;
        double sum_sq = 0.0;
        for (const float v : vals)
        {
            const double d = static_cast<double>(v);
            sum += d;
            sum_sq += d * d;
        }
        const double n = static_cast<double>(vals.size());
        const double mean = sum / n;
        return std::sqrt(sum_sq / n - mean * mean);
    }
} // namespace

TEST(NNInitTest, FanAndGainCalculations)
{
    const auto linear_w = lighter::Tensor::empty({128, 784});
    const auto linear_fan = init::calculate_fan_in_and_fan_out(linear_w);
    EXPECT_EQ(linear_fan.in, 784u);
    EXPECT_EQ(linear_fan.out, 128u);

    const auto conv_w = lighter::Tensor::empty({32, 16, 3, 3});
    const auto conv_fan = init::calculate_fan_in_and_fan_out(conv_w);
    EXPECT_EQ(conv_fan.in, 16u * 9u);
    EXPECT_EQ(conv_fan.out, 32u * 9u);

    const auto v1d = lighter::Tensor::empty({10});
    EXPECT_THROW(static_cast<void>(init::calculate_fan_in_and_fan_out(v1d)),
                 std::invalid_argument);

    EXPECT_DOUBLE_EQ(init::calculate_gain(init::Nonlinearity::LINEAR), 1.0);
    EXPECT_DOUBLE_EQ(init::calculate_gain(init::Nonlinearity::SIGMOID), 1.0);
    EXPECT_DOUBLE_EQ(init::calculate_gain(init::Nonlinearity::TANH), 5.0 / 3.0);
    EXPECT_DOUBLE_EQ(init::calculate_gain(init::Nonlinearity::RELU),
                     std::sqrt(2.0));
    EXPECT_NEAR(
        init::calculate_gain(init::Nonlinearity::LEAKY_RELU, std::sqrt(5.0)),
        1.0 / std::sqrt(3.0), 1e-12);
}

TEST(NNInitTest, ConstantZerosOnesWorkOnRequiresGradLeaves)
{
    auto t = lighter::Tensor::empty({4, 5}, lighter::DType::FLOAT32,
                                    lighter::Device::CPU);
    t.requires_grad_(true);

    init::constant_(t, 3.5);
    for (const float v : to_vec(t))
        EXPECT_FLOAT_EQ(v, 3.5f);
    EXPECT_TRUE(t.requires_grad());
    EXPECT_TRUE(t.is_leaf());

    init::zeros_(t);
    for (const float v : to_vec(t))
        EXPECT_FLOAT_EQ(v, 0.0f);

    init::ones_(t);
    for (const float v : to_vec(t))
        EXPECT_FLOAT_EQ(v, 1.0f);
}

TEST(NNInitTest, XavierAndKaimingMatchExpectedBoundsAndStds)
{
    lighter::manual_seed(42);
    auto w = lighter::Tensor::empty({200, 300});
    w.requires_grad_(true);

    const double xavier_bound = std::sqrt(6.0 / (200.0 + 300.0));
    init::xavier_uniform_(w);
    for (const float v : to_vec(w))
    {
        EXPECT_GE(v, -static_cast<float>(xavier_bound));
        EXPECT_LT(v, static_cast<float>(xavier_bound));
    }

    const double xavier_std = std::sqrt(2.0 / (200.0 + 300.0));
    init::xavier_normal_(w);
    EXPECT_NEAR(compute_std(to_vec(w)), xavier_std, 0.005);

    // Kaiming uniform with a = sqrt(5) matches PyTorch's Linear default:
    // bound = 1 / sqrt(fan_in)
    const double kaiming_bound = 1.0 / std::sqrt(300.0);
    init::kaiming_uniform_(w, std::sqrt(5.0));
    for (const float v : to_vec(w))
    {
        EXPECT_GE(v, -static_cast<float>(kaiming_bound));
        EXPECT_LT(v, static_cast<float>(kaiming_bound));
    }

    // Kaiming normal with ReLU: std = sqrt(2 / fan_in)
    const double kaiming_std = std::sqrt(2.0 / 300.0);
    init::kaiming_normal_(w, 0.0, init::FanMode::FAN_IN,
                          init::Nonlinearity::RELU);
    EXPECT_NEAR(compute_std(to_vec(w)), kaiming_std, 0.005);

    // FAN_OUT uses shape[0] = 200
    const double fan_out_std = std::sqrt(2.0 / 200.0);
    init::kaiming_normal_(w, 0.0, init::FanMode::FAN_OUT,
                          init::Nonlinearity::RELU);
    EXPECT_NEAR(compute_std(to_vec(w)), fan_out_std, 0.006);
}
