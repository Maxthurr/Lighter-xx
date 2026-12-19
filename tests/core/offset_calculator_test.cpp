#include "core/offset_calculator/offset_calculator.hpp"

#include <array>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

TEST(OffsetCalculatorTest, ComputesOffsetForEachArgument)
{
    const lighter::detail::OffsetCalculator<2> calculate_offsets(
        {2, 3}, {std::vector<std::ptrdiff_t>{3, 1},
                 std::vector<std::ptrdiff_t>{0, -1}});

    EXPECT_EQ(calculate_offsets(4),
              (std::array<std::ptrdiff_t, 2>{4, -1}));
    EXPECT_EQ(calculate_offsets(5),
              (std::array<std::ptrdiff_t, 2>{5, -2}));
}

TEST(OffsetCalculatorTest, IncludesBaseOffsetForEachArgument)
{
    const lighter::detail::OffsetCalculator<2> calculate_offsets(
        {2, 3}, {std::vector<std::ptrdiff_t>{3, 1},
                 std::vector<std::ptrdiff_t>{0, -1}},
        {5, 10});

    EXPECT_EQ(calculate_offsets(4),
              (std::array<std::ptrdiff_t, 2>{9, 9}));
    EXPECT_EQ(calculate_offsets(5),
              (std::array<std::ptrdiff_t, 2>{10, 8}));
}
