#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/losses.hpp>
#include <lighter/operations/activations.hpp>
#include <lighter/operations/indexing.hpp>
#include <stdexcept>
#include <vector>

namespace
{
    std::vector<float> to_vec(const lighter::Tensor& t)
    {
        const auto* ptr = static_cast<const float*>(t.data());
        return std::vector<float>(ptr, ptr + t.size());
    }

    float scalar(const lighter::Tensor& t)
    {
        EXPECT_EQ(t.size(), 1u);
        return *static_cast<const float*>(t.data());
    }
} // namespace

TEST(NNLossesTest, ReductionModesAndValidation)
{
    EXPECT_THROW(lighter::nn::MSELoss(static_cast<lighter::nn::Reduction>(99)),
                 std::invalid_argument);
    EXPECT_THROW(lighter::nn::BCELoss(0.0), std::invalid_argument);
    EXPECT_THROW(lighter::nn::BCELoss(0.5), std::invalid_argument);

    const lighter::Tensor pred(std::vector<float>{1.0f, 3.0f, 5.0f}, {3});
    const lighter::Tensor target(std::vector<float>{2.0f, 1.0f, 5.0f}, {3});

    lighter::nn::MSELoss mse_none(lighter::nn::Reduction::NONE);
    EXPECT_EQ(mse_none.reduction(), lighter::nn::Reduction::NONE);
    const auto unreduced = to_vec(mse_none(pred, target));
    ASSERT_EQ(unreduced.size(), 3u);
    EXPECT_FLOAT_EQ(unreduced[0], 1.0f);
    EXPECT_FLOAT_EQ(unreduced[1], 4.0f);
    EXPECT_FLOAT_EQ(unreduced[2], 0.0f);

    lighter::nn::MSELoss mse_sum(lighter::nn::Reduction::SUM);
    EXPECT_FLOAT_EQ(scalar(mse_sum(pred, target)), 5.0f);

    lighter::nn::MSELoss mse_mean;
    EXPECT_EQ(mse_mean.reduction(), lighter::nn::Reduction::MEAN);
    EXPECT_NEAR(scalar(mse_mean(pred, target)), 5.0f / 3.0f, 1e-6f);
}

TEST(NNLossesTest, L1LossForwardAndBackward)
{
    lighter::Tensor pred(std::vector<float>{1.0f, 3.0f}, {2},
                         lighter::Device::CPU, true);
    const lighter::Tensor target(std::vector<float>{2.0f, 1.0f}, {2});

    lighter::nn::L1Loss l1;
    auto loss = l1(pred, target);
    EXPECT_FLOAT_EQ(scalar(loss), 1.5f);

    loss.backward();
    ASSERT_TRUE(pred.grad().has_value());
    const auto g = to_vec(*pred.grad());
    EXPECT_FLOAT_EQ(g[0], -0.5f);
    EXPECT_FLOAT_EQ(g[1], 0.5f);
}

TEST(NNLossesTest, MSELossBackward)
{
    lighter::Tensor pred(std::vector<float>{2.0f, 4.0f}, {2},
                         lighter::Device::CPU, true);
    const lighter::Tensor target(std::vector<float>{1.0f, 2.0f}, {2});

    lighter::nn::MSELoss mse;
    auto loss = mse(pred, target);
    EXPECT_FLOAT_EQ(scalar(loss), 2.5f);

    loss.backward();
    ASSERT_TRUE(pred.grad().has_value());
    const auto g = to_vec(*pred.grad());
    EXPECT_FLOAT_EQ(g[0], 1.0f);
    EXPECT_FLOAT_EQ(g[1], 2.0f);
}

TEST(NNLossesTest, BCELossMatchesFormulaAndStaysFiniteAtBounds)
{
    const lighter::Tensor probs(std::vector<float>{0.0f, 0.5f, 1.0f}, {3});
    const lighter::Tensor targets(std::vector<float>{0.0f, 1.0f, 1.0f}, {3});

    lighter::nn::BCELoss bce;
    const auto loss = bce(probs, targets);
    EXPECT_TRUE(std::isfinite(scalar(loss)));
    EXPECT_NEAR(scalar(loss), -std::log(0.5f) / 3.0f, 1e-4f);
}

TEST(NNLossesTest, BCEWithLogitsMatchesBCELossAndHandlesExtremeLogits)
{
    const lighter::Tensor logits(std::vector<float>{-2.0f, 0.0f, 1.5f, 3.0f},
                                 {4});
    const lighter::Tensor targets(std::vector<float>{0.0f, 1.0f, 0.0f, 1.0f},
                                  {4});

    lighter::nn::BCEWithLogitsLoss bce_logits;
    lighter::nn::BCELoss bce;
    const float actual = scalar(bce_logits(logits, targets));
    const float expected = scalar(bce(lighter::sigmoid(logits), targets));
    EXPECT_NEAR(actual, expected, 1e-5f);

    const lighter::Tensor extreme(std::vector<float>{-100.0f, 100.0f}, {2});
    const lighter::Tensor extreme_target(std::vector<float>{0.0f, 1.0f}, {2});
    const float extreme_loss = scalar(bce_logits(extreme, extreme_target));
    EXPECT_TRUE(std::isfinite(extreme_loss));
    EXPECT_NEAR(extreme_loss, 0.0f, 1e-5f);
}

TEST(NNLossesTest, CrossEntropyLossForwardAndBackward)
{
    lighter::Tensor logits(
        std::vector<float>{2.0f, 1.0f, 0.1f, 0.5f, 2.5f, 0.2f}, {2, 3},
        lighter::Device::CPU, true);
    const lighter::Tensor targets(
        std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}, {2, 3});

    lighter::nn::CrossEntropyLoss ce;
    EXPECT_EQ(ce.dim(), -1);
    auto loss = ce(logits, targets);

    const float expected_0 = -std::log(
        std::exp(2.0f) / (std::exp(2.0f) + std::exp(1.0f) + std::exp(0.1f)));
    const float expected_1 = -std::log(
        std::exp(2.5f) / (std::exp(0.5f) + std::exp(2.5f) + std::exp(0.2f)));
    EXPECT_NEAR(scalar(loss), 0.5f * (expected_0 + expected_1), 1e-5f);

    loss.backward();
    ASSERT_TRUE(logits.grad().has_value());
    const auto g = to_vec(*logits.grad());
    ASSERT_EQ(g.size(), 6u);
    const auto probs = to_vec(lighter::softmax(logits, -1));
    const auto t = to_vec(targets);
    for (std::size_t i = 0; i < 6; ++i)
        EXPECT_NEAR(g[i], (probs[i] - t[i]) / 2.0f, 1e-5f)
            << "grad mismatch at " << i;
}

TEST(NNLossesTest, NLLLossForwardAndBackwardCPU)
{
    lighter::Tensor log_probs(
        std::vector<float>{-0.5f, -1.2f, -2.0f, -1.5f, -0.3f, -2.5f}, {2, 3},
        lighter::Device::CPU, true);
    const lighter::Tensor targets(std::vector<std::int64_t>{0, 1}, {2},
                                  lighter::Device::CPU);

    lighter::nn::NLLLoss nll;
    EXPECT_EQ(nll.dim(), -1);
    auto loss = nll(log_probs, targets);
    EXPECT_NEAR(scalar(loss), 0.5f * (0.5f + 0.3f), 1e-6f);

    lighter::nn::NLLLoss nll_none(-1, lighter::nn::Reduction::NONE);
    EXPECT_EQ(to_vec(nll_none(log_probs, targets)),
              (std::vector<float>{0.5f, 0.3f}));

    lighter::nn::NLLLoss nll_sum(-1, lighter::nn::Reduction::SUM);
    EXPECT_NEAR(scalar(nll_sum(log_probs, targets)), 0.8f, 1e-6f);

    loss.backward();
    ASSERT_TRUE(log_probs.grad().has_value());
    EXPECT_EQ(to_vec(*log_probs.grad()),
              (std::vector<float>{-0.5f, 0.0f, 0.0f, 0.0f, -0.5f, 0.0f}));

    const lighter::Tensor bad_targets(std::vector<std::int64_t>{0, 3}, {2},
                                      lighter::Device::CPU);
    EXPECT_THROW((void)nll(log_probs, bad_targets), std::out_of_range);
}

#ifdef LIGHTER_ENABLE_CUDA
TEST(NNLossesTest, NLLLossForwardAndBackwardCUDA)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device unavailable";

    lighter::Tensor log_probs(
        std::vector<float>{-0.5f, -1.2f, -2.0f, -1.5f, -0.3f, -2.5f}, {2, 3},
        lighter::Device::CUDA, true);
    const lighter::Tensor targets(std::vector<std::int64_t>{0, 1}, {2},
                                  lighter::Device::CUDA);

    lighter::nn::NLLLoss nll;
    auto loss = nll(log_probs, targets);
    EXPECT_NEAR(loss.item<float>(), 0.4f, 1e-6f);

    loss.backward();
    ASSERT_TRUE(log_probs.grad().has_value());
    EXPECT_EQ(log_probs.grad()->to_vector<float>(),
              (std::vector<float>{-0.5f, 0.0f, 0.0f, 0.0f, -0.5f, 0.0f}));
}

TEST(NNLossesTest, CrossEntropyClassIndicesCUDA)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device unavailable";

    lighter::Tensor logits(
        std::vector<float>{2.0f, 1.0f, 0.1f, 0.5f, 2.5f, 0.2f}, {2, 3},
        lighter::Device::CUDA, true);
    const lighter::Tensor class_targets(std::vector<std::int64_t>{0, 1}, {2},
                                        lighter::Device::CUDA);
    const lighter::Tensor one_hot_targets =
        lighter::one_hot(class_targets, 3, lighter::DType::FLOAT32);

    lighter::nn::CrossEntropyLoss ce;
    auto loss = ce(logits, class_targets);
    auto expected = ce(logits, one_hot_targets);
    EXPECT_NEAR(loss.item<float>(), expected.item<float>(), 1e-5f);

    loss.backward();
    ASSERT_TRUE(logits.grad().has_value());
    const auto probs = lighter::softmax(logits, -1).to_vector<float>();
    const auto oh = one_hot_targets.to_vector<float>();
    const auto g = logits.grad()->to_vector<float>();
    for (std::size_t i = 0; i < 6; ++i)
        EXPECT_NEAR(g[i], (probs[i] - oh[i]) / 2.0f, 1e-5f);
}
#endif

TEST(NNLossesTest, CrossEntropyClassIndicesCPU)
{
    lighter::Tensor logits(
        std::vector<float>{2.0f, 1.0f, 0.1f, 0.5f, 2.5f, 0.2f}, {2, 3},
        lighter::Device::CPU, true);
    const lighter::Tensor class_targets(std::vector<std::int64_t>{0, 1}, {2},
                                        lighter::Device::CPU);
    const lighter::Tensor one_hot_targets =
        lighter::one_hot(class_targets, 3, lighter::DType::FLOAT32);

    lighter::nn::CrossEntropyLoss ce;
    auto loss = ce(logits, class_targets);
    auto expected = ce(logits, one_hot_targets);
    EXPECT_NEAR(scalar(loss), scalar(expected), 1e-6f);

    loss.backward();
    ASSERT_TRUE(logits.grad().has_value());
    const auto probs = to_vec(lighter::softmax(logits, -1));
    const auto oh = to_vec(one_hot_targets);
    const auto g = to_vec(*logits.grad());
    for (std::size_t i = 0; i < 6; ++i)
        EXPECT_NEAR(g[i], (probs[i] - oh[i]) / 2.0f, 1e-5f);
}
