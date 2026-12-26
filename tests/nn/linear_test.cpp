#include <cstddef>
#include <gtest/gtest.h>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/init.hpp>
#include <lighter/nn/linear.hpp>
#include <lighter/operations/random.hpp>
#include <lighter/operations/reductions.hpp>
#include <stdexcept>
#include <vector>

namespace
{
    std::vector<float> to_vec(const lighter::Tensor& t)
    {
        const lighter::Tensor cpu_t = t.device() == lighter::Device::CPU ?
                                          t.copy() :
                                          t.to(lighter::Device::CPU);
        const auto* ptr = static_cast<const float*>(cpu_t.data());
        return std::vector<float>(ptr, ptr + cpu_t.size());
    }
} // namespace

TEST(NNLinearTest, ValidatesDimensionsAndRegistersParameters)
{
    EXPECT_THROW(lighter::nn::Linear(0, 4), std::invalid_argument);
    EXPECT_THROW(lighter::nn::Linear(4, 0), std::invalid_argument);

    lighter::manual_seed(42);
    lighter::nn::Linear fc(3, 2);
    EXPECT_EQ(fc.in_features(), 3u);
    EXPECT_EQ(fc.out_features(), 2u);
    EXPECT_EQ(fc.weight()->shape(), (std::vector<std::size_t>{2, 3}));
    ASSERT_NE(fc.bias(), nullptr);
    EXPECT_EQ(fc.bias()->shape(), (std::vector<std::size_t>{2}));
    EXPECT_EQ(fc.parameters().size(), 2u);
    EXPECT_TRUE(fc.named_parameters().contains("weight"));
    EXPECT_TRUE(fc.named_parameters().contains("bias"));

    lighter::nn::Linear no_bias(3, 2, false);
    EXPECT_EQ(no_bias.bias(), nullptr);
    EXPECT_EQ(no_bias.parameters().size(), 1u);
}

TEST(NNLinearTest, ForwardAndBackwardWithCustomInit)
{
    lighter::nn::Linear fc(3, 2);
    lighter::nn::init::constant_(*fc.weight(), 1.0);
    lighter::nn::init::constant_(*fc.bias(), 0.5);

    lighter::Tensor x(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                      {2, 3}, lighter::Device::CPU, true);

    const lighter::Tensor y = fc(x);
    EXPECT_EQ(y.shape(), (std::vector<std::size_t>{2, 2}));
    const auto vy = to_vec(y);
    // Row 0: 1+2+3 + 0.5 = 6.5; Row 1: 4+5+6 + 0.5 = 15.5
    EXPECT_FLOAT_EQ(vy[0], 6.5f);
    EXPECT_FLOAT_EQ(vy[1], 6.5f);
    EXPECT_FLOAT_EQ(vy[2], 15.5f);
    EXPECT_FLOAT_EQ(vy[3], 15.5f);

    y.sum().backward();
    ASSERT_TRUE(fc.bias()->grad().has_value());
    const auto gb = to_vec(*fc.bias()->grad());
    EXPECT_FLOAT_EQ(gb[0], 2.0f);
    EXPECT_FLOAT_EQ(gb[1], 2.0f);

    ASSERT_TRUE(fc.weight()->grad().has_value());
    const auto gw = to_vec(*fc.weight()->grad());
    // Each output row receives grad [1, 1], so dW row = sum over batch = [5, 7,
    // 9]
    EXPECT_FLOAT_EQ(gw[0], 5.0f);
    EXPECT_FLOAT_EQ(gw[1], 7.0f);
    EXPECT_FLOAT_EQ(gw[2], 9.0f);
    EXPECT_FLOAT_EQ(gw[3], 5.0f);
    EXPECT_FLOAT_EQ(gw[4], 7.0f);
    EXPECT_FLOAT_EQ(gw[5], 9.0f);
}

#if defined(LIGHTER_ENABLE_CUDA)
TEST(NNLinearTest, ToCudaKeepsWeightAndBiasSynced)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device is not available";

    lighter::manual_seed(7);
    lighter::nn::Linear fc(4, 3);
    lighter::nn::init::constant_(*fc.weight(), 1.0);
    lighter::nn::init::zeros_(*fc.bias());

    fc.to(lighter::Device::CUDA);
    EXPECT_EQ(fc.weight()->device(), lighter::Device::CUDA);
    EXPECT_EQ(fc.bias()->device(), lighter::Device::CUDA);
    EXPECT_TRUE(fc.weight()->requires_grad());
    EXPECT_TRUE(fc.weight()->is_leaf());

    const auto x = lighter::Tensor(std::vector<float>{1, 1, 1, 1}, {1, 4},
                                   lighter::Device::CUDA);
    const auto y = fc(x);
    EXPECT_EQ(y.device(), lighter::Device::CUDA);
    for (const float v : to_vec(y))
        EXPECT_FLOAT_EQ(v, 4.0f);
}
#endif
