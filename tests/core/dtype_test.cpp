#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/core/dtype.hpp>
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
