#include <cstddef>
#include <gtest/gtest.h>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/activations.hpp>
#include <lighter/nn/init.hpp>
#include <lighter/nn/linear.hpp>
#include <lighter/nn/losses.hpp>
#include <lighter/nn/optimizers.hpp>
#include <lighter/nn/sequential.hpp>
#include <lighter/operations/random.hpp>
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

TEST(NNSequentialTest, BraceInitForwardAndNamedParameters)
{
    lighter::manual_seed(42);
    lighter::nn::Sequential net{
        lighter::nn::Linear(4, 6),
        lighter::nn::ReLU(),
        lighter::nn::Linear(6, 2),
        lighter::nn::Sigmoid(),
    };

    EXPECT_EQ(net.size(), 4u);
    EXPECT_FALSE(net.empty());

    const auto named = net.named_parameters();
    ASSERT_EQ(named.size(), 4u);
    EXPECT_TRUE(named.contains("0.weight"));
    EXPECT_TRUE(named.contains("0.bias"));
    EXPECT_TRUE(named.contains("2.weight"));
    EXPECT_TRUE(named.contains("2.bias"));

    const lighter::Tensor x = lighter::Tensor::randn({3, 4});
    const lighter::Tensor y = net(x);
    EXPECT_EQ(y.shape(), (std::vector<std::size_t>{3, 2}));
    for (const float v : to_vec(y))
    {
        EXPECT_GE(v, 0.0f);
        EXPECT_LE(v, 1.0f);
    }
}

TEST(NNSequentialTest, EmptySequentialThrowsOnForward)
{
    lighter::nn::Sequential empty;
    EXPECT_TRUE(empty.empty());
    EXPECT_EQ(empty.size(), 0u);
    const lighter::Tensor x = lighter::Tensor::ones({2, 2});
    EXPECT_THROW(static_cast<void>(empty(x)), std::logic_error);
}

TEST(NNSequentialTest, EndToEndTrainingReducesLoss)
{
    lighter::manual_seed(123);
    lighter::nn::Sequential net{
        lighter::nn::Linear(4, 8),
        lighter::nn::ReLU(),
        lighter::nn::Linear(8, 2),
    };
    lighter::nn::MSELoss criterion;
    lighter::nn::AdamW opt(net.parameters(), 0.05);

    const lighter::Tensor x = lighter::Tensor::randn({8, 4});
    const lighter::Tensor target = lighter::Tensor::randn({8, 2});

    const float initial_loss = to_vec(criterion(net(x), target))[0];
    for (int step = 0; step < 30; ++step)
    {
        opt.zero_grad();
        auto loss = criterion(net(x), target);
        loss.backward();
        opt.step();
    }
    const float final_loss = to_vec(criterion(net(x), target))[0];
    EXPECT_LT(final_loss, initial_loss * 0.5f);
}

#if defined(LIGHTER_ENABLE_CUDA)
TEST(NNSequentialTest, ToCudaMovesAllSubmodules)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device is not available";

    lighter::manual_seed(7);
    lighter::nn::Sequential net{
        lighter::nn::Linear(4, 5),
        lighter::nn::ReLU(),
        lighter::nn::Linear(5, 2),
    };

    net.to(lighter::Device::CUDA);
    for (const auto& p : net.parameters())
        EXPECT_EQ(p->device(), lighter::Device::CUDA);

    const lighter::Tensor x = lighter::Tensor::randn(
        {2, 4}, lighter::DType::FLOAT32, lighter::Device::CUDA);
    const lighter::Tensor y = net(x);
    EXPECT_EQ(y.device(), lighter::Device::CUDA);
    EXPECT_EQ(y.shape(), (std::vector<std::size_t>{2, 2}));
}
#endif
