#include <cstddef>
#include <gtest/gtest.h>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/activations.hpp>
#include <lighter/operations/activations.hpp>
#include <vector>

namespace
{
    std::vector<float> to_vec(const lighter::Tensor& t)
    {
        const auto* ptr = static_cast<const float*>(t.data());
        return std::vector<float>(ptr, ptr + t.size());
    }

    void expect_tensors_near(const lighter::Tensor& a, const lighter::Tensor& b,
                             float tol = 1e-6f)
    {
        ASSERT_EQ(a.shape(), b.shape());
        const auto va = to_vec(a);
        const auto vb = to_vec(b);
        ASSERT_EQ(va.size(), vb.size());
        for (std::size_t i = 0; i < va.size(); ++i)
            EXPECT_NEAR(va[i], vb[i], tol) << "mismatch at index " << i;
    }
} // namespace

TEST(NNActivationsTest, AllModulesMatchFreeFunctionsAndSupportCallOperator)
{
    const lighter::Tensor x(std::vector<float>{-2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 3.0f},
                            {2, 3});

    lighter::nn::ReLU relu;
    EXPECT_TRUE(relu.parameters().empty());
    expect_tensors_near(relu.forward(x), lighter::relu(x));
    expect_tensors_near(relu(x), lighter::relu(x));

    lighter::nn::LeakyReLU leaky(0.2);
    EXPECT_DOUBLE_EQ(leaky.alpha(), 0.2);
    expect_tensors_near(leaky(x), lighter::leaky_relu(x, 0.2));

    lighter::nn::ELU elu(0.5);
    EXPECT_DOUBLE_EQ(elu.alpha(), 0.5);
    expect_tensors_near(elu(x), lighter::elu(x, 0.5));

    lighter::nn::Sigmoid sigmoid;
    expect_tensors_near(sigmoid(x), lighter::sigmoid(x));

    lighter::nn::Softmax softmax(1);
    EXPECT_EQ(softmax.dim(), 1);
    expect_tensors_near(softmax(x), lighter::softmax(x, 1));

    lighter::nn::LogSoftmax log_softmax(0);
    EXPECT_EQ(log_softmax.dim(), 0);
    expect_tensors_near(log_softmax(x), lighter::log_softmax(x, 0));
}

TEST(NNActivationsTest, BackwardFlowsThroughActivationModule)
{
    lighter::Tensor x(std::vector<float>{-1.0f, 2.0f, 3.0f}, {3},
                      lighter::Device::CPU, true);
    lighter::nn::ReLU relu;
    auto y = relu(x).sum();
    y.backward();

    ASSERT_TRUE(x.grad().has_value());
    const auto g = to_vec(*x.grad());
    EXPECT_FLOAT_EQ(g[0], 0.0f);
    EXPECT_FLOAT_EQ(g[1], 1.0f);
    EXPECT_FLOAT_EQ(g[2], 1.0f);
}
