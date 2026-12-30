#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/core/dtype.hpp>
#include <lighter/core/scalar.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <limits>
#include <stdexcept>

using lighter::DType;
using lighter::Scalar;

TEST(ScalarTest, ConstructorsAndCategories)
{
    constexpr Scalar def;
    static_assert(def.is_integral());
    static_assert(def.dtype() == DType::INT64);
    static_assert(def.to<std::int64_t>() == 0);

    constexpr Scalar b = true;
    static_assert(b.is_boolean());
    static_assert(b.dtype() == DType::BOOL);
    static_assert(b.to<bool>());

    constexpr Scalar i = 42;
    static_assert(i.is_integral());
    static_assert(i.dtype() == DType::INT64);
    static_assert(i.to<std::int32_t>() == 42);
    static_assert(i.is_equal(42.0));

    constexpr Scalar u8 = std::uint8_t{200};
    static_assert(u8.is_integral());
    static_assert(u8.to<std::uint8_t>() == 200);

    constexpr Scalar f = 0.5f;
    static_assert(f.is_floating_point());
    static_assert(f.dtype() == DType::FLOAT64);
    static_assert(f.to<float>() == 0.5f);
    static_assert(f.is_equal(0.5));
}

TEST(ScalarTest, PreservesExactInt64Precision)
{
    constexpr std::int64_t big = (std::int64_t{1} << 60) + 1;
    constexpr Scalar s = big;
    EXPECT_EQ(s.to<std::int64_t>(), big);
    EXPECT_EQ(s.to_checked<std::int64_t>(), big);
}

TEST(ScalarTest, CheckedConversionsValidateRangeAndFiniteness)
{
    EXPECT_EQ(Scalar(5).to_checked<std::uint8_t>(), std::uint8_t{5});
    EXPECT_THROW((void)Scalar(300).to_checked<std::uint8_t>(),
                 std::out_of_range);
    EXPECT_THROW((void)Scalar(-1).to_checked<std::uint8_t>(),
                 std::out_of_range);

    EXPECT_EQ(Scalar(3.9).to_checked<std::int32_t>(), 3);
    EXPECT_THROW((void)Scalar(std::numeric_limits<double>::infinity())
                     .to_checked<std::int32_t>(),
                 std::invalid_argument);
    EXPECT_THROW((void)Scalar(std::numeric_limits<double>::quiet_NaN())
                     .to_checked<std::int32_t>(),
                 std::invalid_argument);
    EXPECT_THROW((void)Scalar(1e20).to_checked<std::int32_t>(),
                 std::out_of_range);

    EXPECT_TRUE(Scalar(1.0).to_checked<bool>());
    EXPECT_FALSE(Scalar(0).to_checked<bool>());
}

TEST(ScalarTest, PromoteTypeWithScalarFollowsPyTorchRules)
{
    namespace dt = lighter::dtype;

    EXPECT_EQ(dt::promote_type_with_scalar(DType::FLOAT32, DType::FLOAT64),
              DType::FLOAT32);
    EXPECT_EQ(dt::promote_type_with_scalar(DType::FLOAT64, DType::FLOAT64),
              DType::FLOAT64);
    EXPECT_EQ(dt::promote_type_with_scalar(DType::INT32, DType::INT64),
              DType::INT32);
    EXPECT_EQ(dt::promote_type_with_scalar(DType::UINT8, DType::INT64),
              DType::UINT8);
    EXPECT_EQ(dt::promote_type_with_scalar(DType::INT32, DType::FLOAT64),
              DType::FLOAT32);
    EXPECT_EQ(dt::promote_type_with_scalar(DType::BOOL, DType::FLOAT64),
              DType::FLOAT32);
    EXPECT_EQ(dt::promote_type_with_scalar(DType::BOOL, DType::INT64),
              DType::INT64);
    EXPECT_EQ(dt::promote_type_with_scalar(DType::INT32, DType::BOOL),
              DType::INT32);

    const auto invalid = static_cast<DType>(-1);
    EXPECT_THROW((void)dt::promote_type_with_scalar(invalid, DType::INT64),
                 std::invalid_argument);
    EXPECT_THROW((void)dt::promote_type_with_scalar(DType::INT32, invalid),
                 std::invalid_argument);
}

TEST(ScalarTest, TensorItemAndScalarPromotion)
{
    const lighter::Tensor t_i32(std::vector<std::int32_t>{4}, {},
                                lighter::Device::CPU);
    const Scalar s = t_i32.item();
    EXPECT_TRUE(s.is_integral());
    EXPECT_EQ(s.to<std::int32_t>(), 4);
    EXPECT_FLOAT_EQ(t_i32.item<float>(), 4.0f);
    EXPECT_DOUBLE_EQ(t_i32.item<double>(), 4.0);

    // float32 + double literal stays float32
    const lighter::Tensor t_f32(std::vector<float>{1.0f, 2.0f}, {2},
                                lighter::Device::CPU);
    EXPECT_EQ((t_f32 + 0.5).dtype(), DType::FLOAT32);

    // int32 + 0.5 promotes to float32
    const lighter::Tensor t_prom = t_i32 + 0.5;
    EXPECT_EQ(t_prom.dtype(), DType::FLOAT32);
    EXPECT_FLOAT_EQ(t_prom.item<float>(), 4.5f);

    // div(int, 1.0) promotes to float32
    const lighter::Tensor t_div = t_i32 / 1.0;
    EXPECT_EQ(t_div.dtype(), DType::FLOAT32);
    EXPECT_FLOAT_EQ(t_div.item<float>(), 4.0f);

    // pow(int, 0.5) uses sqrt fast path and returns float32
    const lighter::Tensor t_sqrt = t_i32.pow(0.5);
    EXPECT_EQ(t_sqrt.dtype(), DType::FLOAT32);
    EXPECT_FLOAT_EQ(t_sqrt.item<float>(), 2.0f);
}
