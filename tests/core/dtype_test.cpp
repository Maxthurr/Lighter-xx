#include <array>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/core/dtype.hpp>
#include <stdexcept>
#include <type_traits>

TEST(DTypeTest, SizesMatchStorageWidths)
{
    EXPECT_EQ(lighter::dtype::size(lighter::DType::BOOL), std::size_t{1});
    EXPECT_EQ(lighter::dtype::size(lighter::DType::INT8), std::size_t{1});
    EXPECT_EQ(lighter::dtype::size(lighter::DType::UINT8), std::size_t{1});
    EXPECT_EQ(lighter::dtype::size(lighter::DType::FLOAT16), std::size_t{2});
    EXPECT_EQ(lighter::dtype::size(lighter::DType::INT32), std::size_t{4});
    EXPECT_EQ(lighter::dtype::size(lighter::DType::FLOAT32), std::size_t{4});
    EXPECT_EQ(lighter::dtype::size(lighter::DType::INT64), std::size_t{8});
    EXPECT_EQ(lighter::dtype::size(lighter::DType::FLOAT64), std::size_t{8});
}

TEST(DTypeTest, NamesAreFrameworkStrings)
{
    EXPECT_EQ(lighter::dtype::name(lighter::DType::BOOL), "bool");
    EXPECT_EQ(lighter::dtype::name(lighter::DType::INT8), "int8");
    EXPECT_EQ(lighter::dtype::name(lighter::DType::UINT8), "uint8");
    EXPECT_EQ(lighter::dtype::name(lighter::DType::INT32), "int32");
    EXPECT_EQ(lighter::dtype::name(lighter::DType::INT64), "int64");
    EXPECT_EQ(lighter::dtype::name(lighter::DType::FLOAT16), "float16");
    EXPECT_EQ(lighter::dtype::name(lighter::DType::FLOAT32), "float32");
    EXPECT_EQ(lighter::dtype::name(lighter::DType::FLOAT64), "float64");
}

TEST(DTypeTest, InvalidTypesThrow)
{
    const auto invalid = static_cast<lighter::DType>(-1);
    EXPECT_THROW((void)lighter::dtype::size(invalid), std::invalid_argument);
    EXPECT_THROW((void)lighter::dtype::name(invalid), std::invalid_argument);
}

TEST(DTypeTest, TypeMappingsMatchCxxTypes)
{
    static_assert(
        std::is_same_v<lighter::dtype::type_of_t<lighter::DType::BOOL>, bool>);
    static_assert(
        std::is_same_v<lighter::dtype::type_of_t<lighter::DType::INT8>,
                       std::int8_t>);
    static_assert(
        std::is_same_v<lighter::dtype::type_of_t<lighter::DType::UINT8>,
                       std::uint8_t>);
    static_assert(
        std::is_same_v<lighter::dtype::type_of_t<lighter::DType::INT32>,
                       std::int32_t>);
    static_assert(
        std::is_same_v<lighter::dtype::type_of_t<lighter::DType::INT64>,
                       std::int64_t>);
    static_assert(
        std::is_same_v<lighter::dtype::type_of_t<lighter::DType::FLOAT32>,
                       float>);
    static_assert(
        std::is_same_v<lighter::dtype::type_of_t<lighter::DType::FLOAT64>,
                       double>);

    std::int32_t value = 42;
    auto* cast = lighter::dtype::cast<lighter::DType::INT32>(&value);
    EXPECT_EQ(cast, &value);
    EXPECT_EQ(*cast, 42);
}

TEST(DTypeTest, DispatchInvokesFunctionWithRuntimeDtype)
{
    const auto type_size =
        lighter::dtype::dispatch(lighter::DType::FLOAT32, []<typename T> {
            return sizeof(T);
        });

    EXPECT_EQ(type_size, sizeof(float));

    EXPECT_THROW(lighter::dtype::dispatch(lighter::DType::FLOAT16,
                                          []<typename T> {
                                              return sizeof(T);
                                          }),
                 std::invalid_argument);
}

TEST(DTypeTest, DispatchRejectsInvalidDtypes)
{
    const auto invalid = static_cast<lighter::DType>(-1);

    EXPECT_THROW(lighter::dtype::dispatch(invalid,
                                          []<typename T> {
                                              return sizeof(T);
                                          }),
                 std::invalid_argument);
}

TEST(DTypeTest, CxxTypesMapBackToDTypes)
{
    static_assert(lighter::dtype::dtype_of_v<bool> == lighter::DType::BOOL);
    static_assert(lighter::dtype::dtype_of_v<std::int8_t> ==
                  lighter::DType::INT8);
    static_assert(lighter::dtype::dtype_of_v<std::uint8_t> ==
                  lighter::DType::UINT8);
    static_assert(lighter::dtype::dtype_of_v<std::int32_t> ==
                  lighter::DType::INT32);
    static_assert(lighter::dtype::dtype_of_v<std::int64_t> ==
                  lighter::DType::INT64);
    static_assert(lighter::dtype::dtype_of_v<float> == lighter::DType::FLOAT32);
    static_assert(lighter::dtype::dtype_of_v<double> ==
                  lighter::DType::FLOAT64);
}

TEST(DTypeTest, ClassificationTraitsMatchAllDTypes)
{
    using lighter::DType;
    namespace dt = lighter::dtype;

    EXPECT_TRUE(dt::is_boolean(DType::BOOL));
    EXPECT_FALSE(dt::is_boolean(DType::INT8));
    EXPECT_FALSE(dt::is_boolean(DType::UINT8));
    EXPECT_FALSE(dt::is_boolean(DType::INT32));
    EXPECT_FALSE(dt::is_boolean(DType::INT64));
    EXPECT_FALSE(dt::is_boolean(DType::FLOAT16));
    EXPECT_FALSE(dt::is_boolean(DType::FLOAT32));
    EXPECT_FALSE(dt::is_boolean(DType::FLOAT64));

    EXPECT_FALSE(dt::is_integral(DType::BOOL));
    EXPECT_TRUE(dt::is_integral(DType::INT8));
    EXPECT_TRUE(dt::is_integral(DType::UINT8));
    EXPECT_TRUE(dt::is_integral(DType::INT32));
    EXPECT_TRUE(dt::is_integral(DType::INT64));
    EXPECT_FALSE(dt::is_integral(DType::FLOAT16));
    EXPECT_FALSE(dt::is_integral(DType::FLOAT32));
    EXPECT_FALSE(dt::is_integral(DType::FLOAT64));

    EXPECT_FALSE(dt::is_signed(DType::BOOL));
    EXPECT_TRUE(dt::is_signed(DType::INT8));
    EXPECT_FALSE(dt::is_signed(DType::UINT8));
    EXPECT_TRUE(dt::is_signed(DType::INT32));
    EXPECT_TRUE(dt::is_signed(DType::INT64));
    EXPECT_TRUE(dt::is_signed(DType::FLOAT16));
    EXPECT_TRUE(dt::is_signed(DType::FLOAT32));
    EXPECT_TRUE(dt::is_signed(DType::FLOAT64));

    EXPECT_FALSE(dt::is_unsigned(DType::BOOL));
    EXPECT_FALSE(dt::is_unsigned(DType::INT8));
    EXPECT_TRUE(dt::is_unsigned(DType::UINT8));
    EXPECT_FALSE(dt::is_unsigned(DType::INT32));
    EXPECT_FALSE(dt::is_unsigned(DType::INT64));
    EXPECT_FALSE(dt::is_unsigned(DType::FLOAT16));
    EXPECT_FALSE(dt::is_unsigned(DType::FLOAT32));
    EXPECT_FALSE(dt::is_unsigned(DType::FLOAT64));

    EXPECT_FALSE(dt::is_floating_point(DType::BOOL));
    EXPECT_FALSE(dt::is_floating_point(DType::INT8));
    EXPECT_FALSE(dt::is_floating_point(DType::UINT8));
    EXPECT_FALSE(dt::is_floating_point(DType::INT32));
    EXPECT_FALSE(dt::is_floating_point(DType::INT64));
    EXPECT_TRUE(dt::is_floating_point(DType::FLOAT16));
    EXPECT_TRUE(dt::is_floating_point(DType::FLOAT32));
    EXPECT_TRUE(dt::is_floating_point(DType::FLOAT64));

    EXPECT_FALSE(dt::is_numeric(DType::BOOL));
    EXPECT_TRUE(dt::is_numeric(DType::INT8));
    EXPECT_TRUE(dt::is_numeric(DType::UINT8));
    EXPECT_TRUE(dt::is_numeric(DType::INT32));
    EXPECT_TRUE(dt::is_numeric(DType::INT64));
    EXPECT_TRUE(dt::is_numeric(DType::FLOAT16));
    EXPECT_TRUE(dt::is_numeric(DType::FLOAT32));
    EXPECT_TRUE(dt::is_numeric(DType::FLOAT64));

    EXPECT_TRUE(dt::is_supported(DType::BOOL));
    EXPECT_TRUE(dt::is_supported(DType::INT8));
    EXPECT_TRUE(dt::is_supported(DType::UINT8));
    EXPECT_TRUE(dt::is_supported(DType::INT32));
    EXPECT_TRUE(dt::is_supported(DType::INT64));
    EXPECT_FALSE(dt::is_supported(DType::FLOAT16));
    EXPECT_TRUE(dt::is_supported(DType::FLOAT32));
    EXPECT_TRUE(dt::is_supported(DType::FLOAT64));

    const auto invalid = static_cast<DType>(-1);
    EXPECT_THROW((void)dt::is_boolean(invalid), std::invalid_argument);
    EXPECT_THROW((void)dt::is_integral(invalid), std::invalid_argument);
    EXPECT_THROW((void)dt::is_signed(invalid), std::invalid_argument);
    EXPECT_THROW((void)dt::is_unsigned(invalid), std::invalid_argument);
    EXPECT_THROW((void)dt::is_floating_point(invalid), std::invalid_argument);
    EXPECT_THROW((void)dt::is_numeric(invalid), std::invalid_argument);
    EXPECT_THROW((void)dt::is_supported(invalid), std::invalid_argument);
}

TEST(DTypeTest, PromoteTypesFollowsExpectedRulesAndSymmetry)
{
    using lighter::DType;
    namespace dt = lighter::dtype;

    constexpr std::array<DType, 8> all_dtypes{
        DType::BOOL,  DType::INT8,    DType::UINT8,   DType::INT32,
        DType::INT64, DType::FLOAT16, DType::FLOAT32, DType::FLOAT64,
    };

    for (const DType a : all_dtypes)
    {
        EXPECT_EQ(dt::promote_types(a, a), a);
        EXPECT_EQ(dt::promote_types(DType::BOOL, a), a);
        EXPECT_EQ(dt::promote_types(a, DType::BOOL), a);
        for (const DType b : all_dtypes)
            EXPECT_EQ(dt::promote_types(a, b), dt::promote_types(b, a));
    }

    EXPECT_EQ(dt::promote_types(DType::UINT8, DType::INT8), DType::INT32);
    EXPECT_EQ(dt::promote_types(DType::INT8, DType::INT32), DType::INT32);
    EXPECT_EQ(dt::promote_types(DType::UINT8, DType::INT32), DType::INT32);
    EXPECT_EQ(dt::promote_types(DType::INT32, DType::INT64), DType::INT64);
    EXPECT_EQ(dt::promote_types(DType::INT64, DType::FLOAT16), DType::FLOAT16);
    EXPECT_EQ(dt::promote_types(DType::INT64, DType::FLOAT32), DType::FLOAT32);
    EXPECT_EQ(dt::promote_types(DType::INT64, DType::FLOAT64), DType::FLOAT64);
    EXPECT_EQ(dt::promote_types(DType::FLOAT16, DType::FLOAT32),
              DType::FLOAT32);
    EXPECT_EQ(dt::promote_types(DType::FLOAT32, DType::FLOAT64),
              DType::FLOAT64);

    const std::array<DType, 3> mixed{DType::BOOL, DType::INT32, DType::FLOAT32};
    EXPECT_EQ(dt::promote_types(mixed), DType::FLOAT32);

    const std::array<DType, 2> signed_unsigned{DType::UINT8, DType::INT8};
    EXPECT_EQ(dt::promote_types(signed_unsigned), DType::INT32);

    const std::array<DType, 1> single{DType::INT8};
    EXPECT_EQ(dt::promote_types(single), DType::INT8);

    const std::array<DType, 0> empty{};
    EXPECT_THROW((void)dt::promote_types(empty), std::invalid_argument);

    const auto invalid = static_cast<DType>(-1);
    EXPECT_THROW((void)dt::promote_types(invalid, DType::FLOAT32),
                 std::invalid_argument);
    EXPECT_THROW((void)dt::promote_types(DType::FLOAT32, invalid),
                 std::invalid_argument);
}

TEST(DTypeTest, CastingRulesMatchLosslessAndSupportedSemantics)
{
    using lighter::DType;
    namespace dt = lighter::dtype;

    EXPECT_TRUE(dt::is_safe_cast(DType::BOOL, DType::INT8));
    EXPECT_TRUE(dt::is_safe_cast(DType::BOOL, DType::FLOAT64));
    EXPECT_FALSE(dt::is_safe_cast(DType::INT8, DType::BOOL));
    EXPECT_FALSE(dt::is_safe_cast(DType::FLOAT32, DType::BOOL));

    EXPECT_TRUE(dt::is_safe_cast(DType::UINT8, DType::INT32));
    EXPECT_TRUE(dt::is_safe_cast(DType::UINT8, DType::FLOAT32));
    EXPECT_FALSE(dt::is_safe_cast(DType::UINT8, DType::INT8));
    EXPECT_FALSE(dt::is_safe_cast(DType::INT8, DType::UINT8));

    EXPECT_TRUE(dt::is_safe_cast(DType::INT8, DType::INT32));
    EXPECT_TRUE(dt::is_safe_cast(DType::INT32, DType::INT64));
    EXPECT_TRUE(dt::is_safe_cast(DType::INT32, DType::FLOAT64));
    EXPECT_FALSE(dt::is_safe_cast(DType::INT32, DType::FLOAT32));
    EXPECT_FALSE(dt::is_safe_cast(DType::INT64, DType::FLOAT32));
    EXPECT_FALSE(dt::is_safe_cast(DType::INT64, DType::FLOAT64));
    EXPECT_FALSE(dt::is_safe_cast(DType::INT64, DType::INT32));

    EXPECT_TRUE(dt::is_safe_cast(DType::FLOAT16, DType::FLOAT32));
    EXPECT_TRUE(dt::is_safe_cast(DType::FLOAT32, DType::FLOAT64));
    EXPECT_FALSE(dt::is_safe_cast(DType::FLOAT64, DType::FLOAT32));
    EXPECT_FALSE(dt::is_safe_cast(DType::FLOAT32, DType::INT32));

    EXPECT_TRUE(dt::can_cast(DType::FLOAT64, DType::INT8));
    EXPECT_TRUE(dt::can_cast(DType::FLOAT32, DType::BOOL));
    EXPECT_FALSE(dt::can_cast(DType::FLOAT16, DType::FLOAT32));
    EXPECT_FALSE(dt::can_cast(DType::FLOAT32, DType::FLOAT16));

    const auto invalid = static_cast<DType>(-1);
    EXPECT_THROW((void)dt::is_safe_cast(invalid, DType::FLOAT32),
                 std::invalid_argument);
    EXPECT_THROW((void)dt::is_safe_cast(DType::FLOAT32, invalid),
                 std::invalid_argument);
    EXPECT_THROW((void)dt::can_cast(invalid, DType::FLOAT32),
                 std::invalid_argument);
    EXPECT_THROW((void)dt::can_cast(DType::FLOAT32, invalid),
                 std::invalid_argument);
}

TEST(DTypeTest, DetailPolicyHelpersReturnExpectedTypes)
{
    using lighter::DType;
    namespace dtd = lighter::dtype::detail;

    EXPECT_EQ(dtd::float_result_type(DType::BOOL), DType::FLOAT32);
    EXPECT_EQ(dtd::float_result_type(DType::INT8), DType::FLOAT32);
    EXPECT_EQ(dtd::float_result_type(DType::UINT8), DType::FLOAT32);
    EXPECT_EQ(dtd::float_result_type(DType::INT32), DType::FLOAT32);
    EXPECT_EQ(dtd::float_result_type(DType::INT64), DType::FLOAT32);
    EXPECT_EQ(dtd::float_result_type(DType::FLOAT16), DType::FLOAT16);
    EXPECT_EQ(dtd::float_result_type(DType::FLOAT32), DType::FLOAT32);
    EXPECT_EQ(dtd::float_result_type(DType::FLOAT64), DType::FLOAT64);

    EXPECT_EQ(dtd::accumulation_type(DType::BOOL), DType::INT64);
    EXPECT_EQ(dtd::accumulation_type(DType::INT8), DType::INT64);
    EXPECT_EQ(dtd::accumulation_type(DType::UINT8), DType::INT64);
    EXPECT_EQ(dtd::accumulation_type(DType::INT32), DType::INT64);
    EXPECT_EQ(dtd::accumulation_type(DType::INT64), DType::INT64);
    EXPECT_EQ(dtd::accumulation_type(DType::FLOAT16), DType::FLOAT16);
    EXPECT_EQ(dtd::accumulation_type(DType::FLOAT32), DType::FLOAT32);
    EXPECT_EQ(dtd::accumulation_type(DType::FLOAT64), DType::FLOAT64);
}

TEST(DTypeTest, DispatchSubsetsAndPairWorkAsExpected)
{
    using lighter::DType;
    namespace dt = lighter::dtype;

    EXPECT_EQ(dt::dispatch_floating(DType::FLOAT32,
                                    []<typename T> {
                                        return sizeof(T);
                                    }),
              sizeof(float));
    EXPECT_EQ(dt::dispatch_floating(DType::FLOAT64,
                                    []<typename T> {
                                        return sizeof(T);
                                    }),
              sizeof(double));
    EXPECT_THROW(dt::dispatch_floating(DType::INT32,
                                       []<typename T> {
                                           return sizeof(T);
                                       }),
                 std::invalid_argument);
    EXPECT_THROW(dt::dispatch_floating(DType::BOOL,
                                       []<typename T> {
                                           return sizeof(T);
                                       }),
                 std::invalid_argument);
    EXPECT_THROW(dt::dispatch_floating(DType::FLOAT16,
                                       []<typename T> {
                                           return sizeof(T);
                                       }),
                 std::invalid_argument);

    EXPECT_EQ(dt::dispatch_numeric(DType::INT32,
                                   []<typename T> {
                                       return sizeof(T);
                                   }),
              sizeof(std::int32_t));
    EXPECT_EQ(dt::dispatch_numeric(DType::FLOAT64,
                                   []<typename T> {
                                       return sizeof(T);
                                   }),
              sizeof(double));
    EXPECT_THROW(dt::dispatch_numeric(DType::BOOL,
                                      []<typename T> {
                                          return sizeof(T);
                                      }),
                 std::invalid_argument);
    EXPECT_THROW(dt::dispatch_numeric(DType::FLOAT16,
                                      []<typename T> {
                                          return sizeof(T);
                                      }),
                 std::invalid_argument);

    const auto pair_size = dt::dispatch_pair(DType::INT8, DType::FLOAT64,
                                             []<typename A, typename B> {
                                                 return sizeof(A) + sizeof(B);
                                             });
    EXPECT_EQ(pair_size, sizeof(std::int8_t) + sizeof(double));
    EXPECT_THROW(dt::dispatch_pair(DType::FLOAT16, DType::FLOAT32,
                                   []<typename A, typename B> {
                                       return sizeof(A) + sizeof(B);
                                   }),
                 std::invalid_argument);
    EXPECT_THROW(dt::dispatch_pair(DType::FLOAT32, static_cast<DType>(-1),
                                   []<typename A, typename B> {
                                       return sizeof(A) + sizeof(B);
                                   }),
                 std::invalid_argument);
}
