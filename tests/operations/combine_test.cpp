#include <cstddef>
#include <gtest/gtest.h>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/combine.hpp>
#include <lighter/operations/reductions.hpp>
#include <stdexcept>
#include <vector>

TEST(CombineOpsTest, CatAlongDim0Dim1AndNegativeDim)
{
    const lighter::Tensor a(std::vector<float>{1, 2, 3, 4}, {2, 2});
    const lighter::Tensor b(std::vector<float>{5, 6}, {1, 2});

    const auto c0 = lighter::cat({a, b}, 0);
    EXPECT_EQ(c0.shape(), (std::vector<std::size_t>{3, 2}));
    EXPECT_EQ(c0.to_vector<float>(), (std::vector<float>{1, 2, 3, 4, 5, 6}));

    const lighter::Tensor c(std::vector<float>{7, 8}, {2, 1});
    const auto c1 = lighter::Tensor::cat({a, c}, 1);
    EXPECT_EQ(c1.shape(), (std::vector<std::size_t>{2, 3}));
    EXPECT_EQ(c1.to_vector<float>(), (std::vector<float>{1, 2, 7, 3, 4, 8}));

    const auto c_neg = lighter::cat({a, c}, -1);
    EXPECT_EQ(c_neg.shape(), c1.shape());
    EXPECT_EQ(c_neg.to_vector<float>(), c1.to_vector<float>());
}

TEST(CombineOpsTest, CatHandlesNonContiguousInputsAndBackward)
{
    lighter::Tensor a(std::vector<float>{1, 2, 3, 4}, {2, 2},
                      lighter::Device::CPU, true);
    lighter::Tensor b(std::vector<float>{5, 6, 7, 8}, {2, 2},
                      lighter::Device::CPU, true);

    const auto out = lighter::cat({a.T(), b}, 1);
    EXPECT_EQ(out.shape(), (std::vector<std::size_t>{2, 4}));
    EXPECT_EQ(out.to_vector<float>(),
              (std::vector<float>{1, 3, 5, 6, 2, 4, 7, 8}));

    const auto out0 = lighter::cat({a.T(), b}, 0);
    EXPECT_EQ(out0.shape(), (std::vector<std::size_t>{4, 2}));
    EXPECT_EQ(out0.to_vector<float>(),
              (std::vector<float>{1, 3, 2, 4, 5, 6, 7, 8}));

    out.sum().backward();
    ASSERT_TRUE(a.grad().has_value());
    ASSERT_TRUE(b.grad().has_value());
    EXPECT_EQ(a.grad()->to_vector<float>(), (std::vector<float>{1, 1, 1, 1}));
    EXPECT_EQ(b.grad()->to_vector<float>(), (std::vector<float>{1, 1, 1, 1}));
}

TEST(CombineOpsTest, StackAlongNewDimensionsAndBackward)
{
    lighter::Tensor a(std::vector<float>{1, 2, 3}, {3}, lighter::Device::CPU,
                      true);
    lighter::Tensor b(std::vector<float>{4, 5, 6}, {3}, lighter::Device::CPU,
                      true);

    const auto s0 = lighter::stack({a, b}, 0);
    EXPECT_EQ(s0.shape(), (std::vector<std::size_t>{2, 3}));
    EXPECT_EQ(s0.to_vector<float>(), (std::vector<float>{1, 2, 3, 4, 5, 6}));

    const auto s1 = lighter::Tensor::stack({a, b}, -1);
    EXPECT_EQ(s1.shape(), (std::vector<std::size_t>{3, 2}));
    EXPECT_EQ(s1.to_vector<float>(), (std::vector<float>{1, 4, 2, 5, 3, 6}));

    s0.sum().backward();
    ASSERT_TRUE(a.grad().has_value());
    ASSERT_TRUE(b.grad().has_value());
    EXPECT_EQ(a.grad()->to_vector<float>(), (std::vector<float>{1, 1, 1}));
    EXPECT_EQ(b.grad()->to_vector<float>(), (std::vector<float>{1, 1, 1}));
}

TEST(CombineOpsTest, ValidatesInputs)
{
    EXPECT_THROW(static_cast<void>(lighter::cat({})), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(lighter::stack({})), std::invalid_argument);

    const lighter::Tensor a(std::vector<float>{1, 2}, {2});
    const lighter::Tensor b(std::vector<float>{1, 2, 3}, {3});
    EXPECT_THROW(static_cast<void>(lighter::stack({a, b})),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(lighter::cat({a}, 2)),
                 std::invalid_argument);
}

#if defined(LIGHTER_ENABLE_CUDA)
TEST(CombineOpsTest, CatAndStackWorkOnCuda)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device is not available";

    const lighter::Tensor a(std::vector<float>{1, 2, 3, 4}, {2, 2},
                            lighter::Device::CUDA);
    const lighter::Tensor b(std::vector<float>{5, 6, 7, 8}, {2, 2},
                            lighter::Device::CUDA);

    const auto c = lighter::cat({a, b}, 1);
    EXPECT_EQ(c.device(), lighter::Device::CUDA);
    EXPECT_EQ(c.shape(), (std::vector<std::size_t>{2, 4}));
    EXPECT_EQ(c.to_vector<float>(),
              (std::vector<float>{1, 2, 5, 6, 3, 4, 7, 8}));

    const auto c_strided = lighter::cat({a.T(), b}, 1);
    EXPECT_EQ(c_strided.device(), lighter::Device::CUDA);
    EXPECT_EQ(c_strided.shape(), (std::vector<std::size_t>{2, 4}));
    EXPECT_EQ(c_strided.to_vector<float>(),
              (std::vector<float>{1, 3, 5, 6, 2, 4, 7, 8}));

    const auto s = lighter::stack({a, b}, 0);
    EXPECT_EQ(s.device(), lighter::Device::CUDA);
    EXPECT_EQ(s.shape(), (std::vector<std::size_t>{2, 2, 2}));
    EXPECT_EQ(s.to_vector<float>(),
              (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}));
}
#endif

TEST(CombineTest, MixedDTypePromotionCPU)
{
    const lighter::Tensor ints(std::vector<std::int32_t>{1, 2, 3, 4}, {2, 2},
                               lighter::Device::CPU);
    lighter::Tensor floats(std::vector<float>{0.5f, 1.5f, 2.5f, 3.5f}, {2, 2},
                           lighter::Device::CPU, true);

    const auto c = lighter::cat({ints, floats}, 0);
    EXPECT_EQ(c.dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(c.to_vector<float>(),
              (std::vector<float>{1, 2, 3, 4, 0.5f, 1.5f, 2.5f, 3.5f}));

    const auto s = lighter::stack({ints, floats}, 0);
    EXPECT_EQ(s.dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(s.shape(), (std::vector<std::size_t>{2, 2, 2}));

    // Mixed INT32 + FLOAT64 -> FLOAT64, autograd casts back to FLOAT32
    lighter::Tensor f64(std::vector<double>{2.0, 4.0, 6.0, 8.0}, {2, 2},
                        lighter::Device::CPU, true);
    auto loss = lighter::cat({floats, f64}, 0).sum();
    EXPECT_EQ(loss.dtype(), lighter::DType::FLOAT64);
    loss.backward();

    ASSERT_TRUE(floats.grad().has_value());
    EXPECT_EQ(floats.grad()->dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(floats.grad()->to_vector<float>(),
              (std::vector<float>{1, 1, 1, 1}));
}
