#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/activations.hpp>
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
#endif
