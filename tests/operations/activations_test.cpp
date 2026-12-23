#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/activations.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/reductions.hpp>
#include <lighter/operations/views.hpp>
#include <limits>
#include <vector>

#ifdef LIGHTER_ENABLE_CUDA
#include "memory/data_transfer.hpp"

#include <lighter/backend/cuda/availability.hpp>
#endif

namespace
{
    std::vector<float> read_values(const lighter::Tensor& result)
    {
        const lighter::Tensor contig =
            result.is_contiguous() ? result : result.copy();
        std::vector<float> actual(contig.size());
        if (contig.size() == 0)
            return actual;
        if (contig.device() == lighter::Device::CPU)
        {
            const auto* data = static_cast<const float*>(contig.data());
            std::copy(data, data + contig.size(), actual.begin());
        }
#ifdef LIGHTER_ENABLE_CUDA
        else
        {
            lighter::memory::transfer_data(contig.data(), contig.device(),
                                           actual.data(), lighter::Device::CPU,
                                           contig.size() * sizeof(float));
        }
#endif
        return actual;
    }

    void expect_values_near(const lighter::Tensor& result,
                            const std::vector<float>& expected,
                            float tol = 1e-5f)
    {
        const auto actual = read_values(result);
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
        {
            if (std::isnan(expected[i]))
                EXPECT_TRUE(std::isnan(actual[i])) << "index " << i;
            else
                EXPECT_NEAR(actual[i], expected[i], tol) << "index " << i;
        }
    }

    bool cuda_available()
    {
#ifdef LIGHTER_ENABLE_CUDA
        return lighter::cuda::is_available();
#else
        return false;
#endif
    }

    void test_relu(lighter::Device device)
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor x(
            std::vector<float>{-2.5f, -0.0f, 0.0f, 1.5f, 4.0f, nan}, {6},
            device);
        expect_values_near(lighter::relu(x),
                           {0.0f, 0.0f, 0.0f, 1.5f, 4.0f, nan}, 0.0f);

        // Non-contiguous view
        const lighter::Tensor m(std::vector<float>{-1.0f, 2.0f, -3.0f, 4.0f},
                                {2, 2}, device);
        expect_values_near(lighter::relu(m.T()), {0.0f, 0.0f, 2.0f, 4.0f},
                           0.0f);

        // Empty tensor
        const lighter::Tensor empty(std::vector<float>{}, {0}, device);
        expect_values_near(lighter::relu(empty), {}, 0.0f);

        // Autograd (subgradient at 0 is 0)
        lighter::Tensor xg(std::vector<float>{-2.0f, 0.0f, 3.0f}, {3}, device);
        xg.requires_grad_(true);
        lighter::Tensor y = lighter::sum(lighter::relu(xg));
        y.backward();
        ASSERT_TRUE(xg.grad().has_value());
        expect_values_near(*xg.grad(), {0.0f, 0.0f, 1.0f}, 0.0f);

        // no_grad skips graph tracking
        {
            lighter::NoGrad guard;
            const lighter::Tensor ng = lighter::relu(xg);
            EXPECT_FALSE(ng.requires_grad());
        }
    }

    void test_leaky_relu(lighter::Device device)
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor x(std::vector<float>{-2.0f, 0.0f, 3.0f, nan}, {4},
                                device);
        expect_values_near(lighter::leaky_relu(x), {-0.02f, 0.0f, 3.0f, nan});
        expect_values_near(lighter::leaky_relu(x, 0.2),
                           {-0.4f, 0.0f, 3.0f, nan});

        // Autograd with positive alpha
        lighter::Tensor xg(std::vector<float>{-2.0f, 0.0f, 3.0f}, {3}, device);
        xg.requires_grad_(true);
        lighter::sum(lighter::leaky_relu(xg, 0.25)).backward();
        ASSERT_TRUE(xg.grad().has_value());
        expect_values_near(*xg.grad(), {0.25f, 0.25f, 1.0f});

        // Autograd with negative alpha (verifies saved input is used, not
        // output)
        lighter::Tensor xn(std::vector<float>{-2.0f, 0.0f, 3.0f}, {3}, device);
        xn.requires_grad_(true);
        lighter::sum(lighter::leaky_relu(xn, -0.5)).backward();
        ASSERT_TRUE(xn.grad().has_value());
        expect_values_near(*xn.grad(), {-0.5f, -0.5f, 1.0f});

        // Integer dtype does not truncate alpha to 0
        if (device == lighter::Device::CPU)
        {
            const lighter::Tensor xi(std::vector<std::int32_t>{-10, 0, 5}, {3},
                                     device);
            const lighter::Tensor yi = lighter::leaky_relu(xi, 0.5);
            const auto* data = static_cast<const std::int32_t*>(yi.data());
            EXPECT_EQ(data[0], -5);
            EXPECT_EQ(data[1], 0);
            EXPECT_EQ(data[2], 5);
        }
    }

    void test_elu(lighter::Device device)
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor x(std::vector<float>{-1.0f, 0.0f, 2.0f, nan}, {4},
                                device);
        expect_values_near(lighter::elu(x),
                           {std::expm1(-1.0f), 0.0f, 2.0f, nan});
        expect_values_near(lighter::elu(x, 2.0),
                           {2.0f * std::expm1(-1.0f), 0.0f, 2.0f, nan});

        // Autograd
        lighter::Tensor xg(std::vector<float>{-1.0f, 0.0f, 2.0f}, {3}, device);
        xg.requires_grad_(true);
        lighter::sum(lighter::elu(xg, 1.5)).backward();
        ASSERT_TRUE(xg.grad().has_value());
        expect_values_near(*xg.grad(), {1.5f * std::exp(-1.0f), 1.5f, 1.0f});
    }

    void test_sigmoid(lighter::Device device)
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor x(
            std::vector<float>{-100.0f, -1.0f, 0.0f, 1.0f, 100.0f, nan}, {6},
            device);
        expect_values_near(lighter::sigmoid(x),
                           {0.0f, 1.0f / (1.0f + std::exp(1.0f)), 0.5f,
                            1.0f / (1.0f + std::exp(-1.0f)), 1.0f, nan});

        // Autograd: d/dx sigmoid(x) = s * (1 - s)
        lighter::Tensor xg(std::vector<float>{-1.0f, 0.0f, 2.0f}, {3}, device);
        xg.requires_grad_(true);
        const lighter::Tensor s = lighter::sigmoid(xg);
        lighter::sum(s).backward();
        const float s0 = 1.0f / (1.0f + std::exp(1.0f));
        const float s1 = 0.5f;
        const float s2 = 1.0f / (1.0f + std::exp(-2.0f));
        ASSERT_TRUE(xg.grad().has_value());
        expect_values_near(
            *xg.grad(), {s0 * (1.0f - s0), s1 * (1.0f - s1), s2 * (1.0f - s2)});
    }

    std::vector<float> ref_softmax_1d(const std::vector<float>& v)
    {
        const float m = *std::max_element(v.begin(), v.end());
        std::vector<float> out(v.size());
        float total = 0.0f;
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            out[i] = std::exp(v[i] - m);
            total += out[i];
        }
        for (float& e : out)
            e /= total;
        return out;
    }

    void test_softmax(lighter::Device device)
    {
        // 1-D forward
        const std::vector<float> v{1.0f, 2.0f, 3.0f};
        const auto s_ref = ref_softmax_1d(v);
        const lighter::Tensor x(v, {3}, device);
        expect_values_near(lighter::softmax(x), s_ref);

        // Numerical stability with large values
        const lighter::Tensor big(std::vector<float>{1000.0f, 1001.0f, 1002.0f},
                                  {3}, device);
        expect_values_near(lighter::softmax(big), s_ref);

        // 2-D along dim = -1 (rows) and dim = 0 (columns)
        const lighter::Tensor m(
            std::vector<float>{1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f}, {2, 3},
            device);
        expect_values_near(
            lighter::softmax(m, -1),
            {s_ref[0], s_ref[1], s_ref[2], 1.0f / 3.0f, 1.0f / 3.0f,
             1.0f / 3.0f});

        const auto c0 = ref_softmax_1d({1.0f, 0.0f});
        const auto c1 = ref_softmax_1d({2.0f, 0.0f});
        const auto c2 = ref_softmax_1d({3.0f, 0.0f});
        expect_values_near(lighter::softmax(m, 0),
                           {c0[0], c1[0], c2[0], c0[1], c1[1], c2[1]});

        // Non-contiguous view
        expect_values_near(lighter::softmax(m.T(), 0),
                           {s_ref[0], 1.0f / 3.0f, s_ref[1], 1.0f / 3.0f,
                            s_ref[2], 1.0f / 3.0f});

        // Autograd: d/dx sum(softmax(x)) == 0
        lighter::Tensor x0(v, {3}, device);
        x0.requires_grad_(true);
        lighter::sum(lighter::softmax(x0)).backward();
        ASSERT_TRUE(x0.grad().has_value());
        expect_values_near(*x0.grad(), {0.0f, 0.0f, 0.0f});

        // Autograd: weighted loss d/dx sum(w * softmax(x)) = s * (w - sum(w*s))
        const std::vector<float> wv{0.5f, -1.0f, 2.0f};
        const lighter::Tensor w(wv, {3}, device);
        lighter::Tensor xw(v, {3}, device);
        xw.requires_grad_(true);
        lighter::sum(w * lighter::softmax(xw)).backward();
        float dot = 0.0f;
        for (std::size_t i = 0; i < 3; ++i)
            dot += wv[i] * s_ref[i];
        std::vector<float> expected_grad(3);
        for (std::size_t i = 0; i < 3; ++i)
            expected_grad[i] = s_ref[i] * (wv[i] - dot);
        ASSERT_TRUE(xw.grad().has_value());
        expect_values_near(*xw.grad(), expected_grad);

        // no_grad skips graph tracking
        {
            lighter::NoGrad guard;
            const lighter::Tensor ng = lighter::softmax(xw);
            EXPECT_FALSE(ng.requires_grad());
        }
    }

    void test_log_softmax(lighter::Device device)
    {
        const std::vector<float> v{1.0f, 2.0f, 3.0f};
        const auto s_ref = ref_softmax_1d(v);
        const std::vector<float> ls_ref{std::log(s_ref[0]), std::log(s_ref[1]),
                                        std::log(s_ref[2])};

        // 1-D forward
        const lighter::Tensor x(v, {3}, device);
        expect_values_near(lighter::log_softmax(x), ls_ref);

        // Numerical stability with large values and wide spread
        const lighter::Tensor big(std::vector<float>{1000.0f, 1001.0f, 1002.0f},
                                  {3}, device);
        expect_values_near(lighter::log_softmax(big), ls_ref);

        // 2-D along dim = -1 and dim = 0
        const lighter::Tensor m(
            std::vector<float>{1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f}, {2, 3},
            device);
        const float neg_ln3 = -std::log(3.0f);
        expect_values_near(lighter::log_softmax(m, -1),
                           {ls_ref[0], ls_ref[1], ls_ref[2], neg_ln3, neg_ln3,
                            neg_ln3});

        const auto c0 = ref_softmax_1d({1.0f, 0.0f});
        const auto c1 = ref_softmax_1d({2.0f, 0.0f});
        const auto c2 = ref_softmax_1d({3.0f, 0.0f});
        expect_values_near(
            lighter::log_softmax(m, 0),
            {std::log(c0[0]), std::log(c1[0]), std::log(c2[0]), std::log(c0[1]),
             std::log(c1[1]), std::log(c2[1])});

        // Autograd: d/dx sum(log_softmax(x)) = 1 - n * s
        lighter::Tensor x0(v, {3}, device);
        x0.requires_grad_(true);
        lighter::sum(lighter::log_softmax(x0)).backward();
        ASSERT_TRUE(x0.grad().has_value());
        expect_values_near(*x0.grad(), {1.0f - 3.0f * s_ref[0],
                                        1.0f - 3.0f * s_ref[1],
                                        1.0f - 3.0f * s_ref[2]});

        // Autograd: weighted loss d/dx sum(w * log_softmax(x)) = w - s * sum(w)
        const std::vector<float> wv{0.5f, -1.0f, 2.0f};
        const float w_sum = wv[0] + wv[1] + wv[2];
        const lighter::Tensor w(wv, {3}, device);
        lighter::Tensor xw(v, {3}, device);
        xw.requires_grad_(true);
        lighter::sum(w * lighter::log_softmax(xw)).backward();
        ASSERT_TRUE(xw.grad().has_value());
        expect_values_near(*xw.grad(), {wv[0] - s_ref[0] * w_sum,
                                        wv[1] - s_ref[1] * w_sum,
                                        wv[2] - s_ref[2] * w_sum});

        // no_grad skips graph tracking
        {
            lighter::NoGrad guard;
            const lighter::Tensor ng = lighter::log_softmax(xw);
            EXPECT_FALSE(ng.requires_grad());
        }
    }
} // namespace

TEST(ActivationsTest, ReLUCPU)
{
    test_relu(lighter::Device::CPU);
}

TEST(ActivationsTest, LeakyReLUCPU)
{
    test_leaky_relu(lighter::Device::CPU);
}

TEST(ActivationsTest, ELUCPU)
{
    test_elu(lighter::Device::CPU);
}

TEST(ActivationsTest, SigmoidCPU)
{
    test_sigmoid(lighter::Device::CPU);
}

TEST(ActivationsTest, SoftmaxCPU)
{
    test_softmax(lighter::Device::CPU);
}

TEST(ActivationsTest, LogSoftmaxCPU)
{
    test_log_softmax(lighter::Device::CPU);
}

#ifdef LIGHTER_ENABLE_CUDA
TEST(ActivationsTest, ReLUCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_relu(lighter::Device::CUDA);
}

TEST(ActivationsTest, LeakyReLUCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_leaky_relu(lighter::Device::CUDA);
}

TEST(ActivationsTest, ELUCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_elu(lighter::Device::CUDA);
}

TEST(ActivationsTest, SigmoidCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_sigmoid(lighter::Device::CUDA);
}

TEST(ActivationsTest, SoftmaxCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_softmax(lighter::Device::CUDA);
}

TEST(ActivationsTest, LogSoftmaxCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_log_softmax(lighter::Device::CUDA);
}
#endif
