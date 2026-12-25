#include "backends/random.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace
{
    using lighter::random::box_muller;
    using lighter::random::elements_per_block;
    using lighter::random::make_counter;
    using lighter::random::make_key;
    using lighter::random::philox4x32_10;
    using lighter::random::Uint32x2;
    using lighter::random::Uint32x4;
    using lighter::random::uniform_double;
    using lighter::random::uniform_float;
    using lighter::random::uniform_open_double;
    using lighter::random::uniform_open_float;

    std::size_t hamming_distance(Uint32x4 a, Uint32x4 b)
    {
        return static_cast<std::size_t>(std::popcount(a.x ^ b.x) +
                                        std::popcount(a.y ^ b.y) +
                                        std::popcount(a.z ^ b.z) +
                                        std::popcount(a.w ^ b.w));
    }

    Uint32x4 flip_bit(Uint32x4 ctr, std::size_t bit)
    {
        const std::uint32_t mask = std::uint32_t{1} << (bit % 32);
        switch (bit / 32)
        {
        case 0:
            ctr.x ^= mask;
            break;
        case 1:
            ctr.y ^= mask;
            break;
        case 2:
            ctr.z ^= mask;
            break;
        default:
            ctr.w ^= mask;
            break;
        }
        return ctr;
    }

    Uint32x2 flip_bit(Uint32x2 key, std::size_t bit)
    {
        const std::uint32_t mask = std::uint32_t{1} << (bit % 32);
        if (bit < 32)
            key.x ^= mask;
        else
            key.y ^= mask;
        return key;
    }
} // namespace

TEST(PhiloxRandomTest, HelpersMatchExpectedLayout)
{
    EXPECT_EQ(elements_per_block<float>(), 4u);
    EXPECT_EQ(elements_per_block<double>(), 2u);

    const std::uint64_t value = 0x123456789ABCDEF0ull;
    const Uint32x4 ctr = make_counter(value);
    EXPECT_EQ(ctr.x, 0x9ABCDEF0u);
    EXPECT_EQ(ctr.y, 0x12345678u);
    EXPECT_EQ(ctr.z, 0u);
    EXPECT_EQ(ctr.w, 0u);

    const Uint32x2 key = make_key(value);
    EXPECT_EQ(key.x, 0x9ABCDEF0u);
    EXPECT_EQ(key.y, 0x12345678u);
}

TEST(PhiloxRandomTest, IsDeterministicAndSensitiveToCounterAndKey)
{
    const Uint32x4 ctr = make_counter(42);
    const Uint32x2 key = make_key(1337);

    const Uint32x4 a = philox4x32_10(ctr, key);
    const Uint32x4 b = philox4x32_10(ctr, key);
    EXPECT_EQ(a.x, b.x);
    EXPECT_EQ(a.y, b.y);
    EXPECT_EQ(a.z, b.z);
    EXPECT_EQ(a.w, b.w);

    const Uint32x4 diff_ctr = philox4x32_10(make_counter(43), key);
    EXPECT_GT(hamming_distance(a, diff_ctr), 32u);

    const Uint32x4 diff_key = philox4x32_10(ctr, make_key(1338));
    EXPECT_GT(hamming_distance(a, diff_key), 32u);
}

TEST(PhiloxRandomTest, PassesAvalancheCheck)
{
    constexpr std::size_t k_samples = 64;
    const Uint32x2 base_key = make_key(0xCAFEBABE12345678ull);

    std::size_t ctr_total_flips = 0;
    std::size_t ctr_tests = 0;
    for (std::size_t s = 0; s < k_samples; ++s)
    {
        const Uint32x4 ctr = make_counter(s * 97 + 1);
        const Uint32x4 ref = philox4x32_10(ctr, base_key);
        for (std::size_t bit = 0; bit < 128; ++bit)
        {
            ctr_total_flips +=
                hamming_distance(ref, philox4x32_10(flip_bit(ctr, bit), base_key));
            ++ctr_tests;
        }
    }
    const double ctr_mean_flips =
        static_cast<double>(ctr_total_flips) / static_cast<double>(ctr_tests);
    EXPECT_NEAR(ctr_mean_flips, 64.0, 1.5);

    std::size_t key_total_flips = 0;
    std::size_t key_tests = 0;
    for (std::size_t s = 0; s < k_samples; ++s)
    {
        const Uint32x4 ctr = make_counter(s * 131 + 7);
        const Uint32x2 key = make_key(s * 17 + 3);
        const Uint32x4 ref = philox4x32_10(ctr, key);
        for (std::size_t bit = 0; bit < 64; ++bit)
        {
            key_total_flips +=
                hamming_distance(ref, philox4x32_10(ctr, flip_bit(key, bit)));
            ++key_tests;
        }
    }
    const double key_mean_flips =
        static_cast<double>(key_total_flips) / static_cast<double>(key_tests);
    EXPECT_NEAR(key_mean_flips, 64.0, 1.5);
}

TEST(PhiloxRandomTest, AllOutputBitPositionsAreBalanced)
{
    constexpr std::size_t k_blocks = 10000;
    constexpr std::size_t k_words = k_blocks * 4;
    std::array<std::size_t, 32> ones{};
    const Uint32x2 key = make_key(2026);

    for (std::size_t b = 0; b < k_blocks; ++b)
    {
        const Uint32x4 r = philox4x32_10(make_counter(b), key);
        const std::array<std::uint32_t, 4> words{r.x, r.y, r.z, r.w};
        for (const std::uint32_t w : words)
        {
            for (std::size_t bit = 0; bit < 32; ++bit)
                ones[bit] += (w >> bit) & 1u;
        }
    }

    for (std::size_t bit = 0; bit < 32; ++bit)
    {
        const double ratio =
            static_cast<double>(ones[bit]) / static_cast<double>(k_words);
        EXPECT_NEAR(ratio, 0.5, 0.015) << "bit position " << bit;
    }
}

TEST(PhiloxRandomTest, UniformConversionsRespectBounds)
{
    const std::uint32_t max_u32 = std::numeric_limits<std::uint32_t>::max();

    EXPECT_EQ(uniform_float(0u), 0.0f);
    EXPECT_GE(uniform_float(max_u32), 0.0f);
    EXPECT_LT(uniform_float(max_u32), 1.0f);

    EXPECT_EQ(uniform_double(0u, 0u), 0.0);
    EXPECT_GE(uniform_double(max_u32, max_u32), 0.0);
    EXPECT_LT(uniform_double(max_u32, max_u32), 1.0);

    EXPECT_GT(uniform_open_float(0u), 0.0f);
    EXPECT_LE(uniform_open_float(max_u32), 1.0f);
    EXPECT_TRUE(std::isfinite(std::log(uniform_open_float(0u))));
    EXPECT_TRUE(std::isfinite(std::log(uniform_open_float(max_u32))));

    EXPECT_GT(uniform_open_double(0u, 0u), 0.0);
    EXPECT_LE(uniform_open_double(max_u32, max_u32), 1.0);
    EXPECT_TRUE(std::isfinite(std::log(uniform_open_double(0u, 0u))));
    EXPECT_TRUE(std::isfinite(std::log(uniform_open_double(max_u32, max_u32))));
}

TEST(PhiloxRandomTest, UniformFloatPassesMomentsChiSquareAndAutocorrelation)
{
    constexpr std::size_t k_blocks = 25000;
    constexpr std::size_t k_count = k_blocks * 4;
    constexpr std::size_t k_bins = 100;

    std::array<std::size_t, k_bins> hist{};
    const Uint32x2 key = make_key(777);

    double sum = 0.0;
    double sum_sq = 0.0;
    double lag_sum = 0.0;
    double prev = 0.0;
    bool has_prev = false;

    for (std::size_t b = 0; b < k_blocks; ++b)
    {
        const Uint32x4 r = philox4x32_10(make_counter(b), key);
        const std::array<float, 4> vals{uniform_float(r.x), uniform_float(r.y),
                                        uniform_float(r.z), uniform_float(r.w)};
        for (const float v : vals)
        {
            ASSERT_GE(v, 0.0f);
            ASSERT_LT(v, 1.0f);

            const auto bin = static_cast<std::size_t>(v * k_bins);
            ++hist[bin];

            const double dv = static_cast<double>(v);
            sum += dv;
            sum_sq += dv * dv;
            if (has_prev)
                lag_sum += (dv - 0.5) * (prev - 0.5);
            prev = dv;
            has_prev = true;
        }
    }

    const double n = static_cast<double>(k_count);
    const double mean = sum / n;
    const double variance = (sum_sq / n) - (mean * mean);
    EXPECT_NEAR(mean, 0.5, 0.005);
    EXPECT_NEAR(variance, 1.0 / 12.0, 0.003);

    // Pearson chi-square test across 100 bins (df = 99, E[chi2] = 99)
    const double expected = n / static_cast<double>(k_bins);
    double chi_square = 0.0;
    for (const std::size_t count : hist)
    {
        const double diff = static_cast<double>(count) - expected;
        chi_square += (diff * diff) / expected;
    }
    EXPECT_LT(chi_square, 160.0);

    // Lag-1 autocorrelation should be near zero
    const double autocorr = lag_sum / ((n - 1.0) * (1.0 / 12.0));
    EXPECT_NEAR(autocorr, 0.0, 0.015);
}

TEST(PhiloxRandomTest, UniformDoubleMatchesExpectedMoments)
{
    constexpr std::size_t k_blocks = 25000;
    constexpr std::size_t k_count = k_blocks * 2;
    const Uint32x2 key = make_key(987654321ull);

    double sum = 0.0;
    double sum_sq = 0.0;

    for (std::size_t b = 0; b < k_blocks; ++b)
    {
        const Uint32x4 r = philox4x32_10(make_counter(b), key);
        const std::array<double, 2> vals{uniform_double(r.x, r.y),
                                         uniform_double(r.z, r.w)};
        for (const double v : vals)
        {
            ASSERT_GE(v, 0.0);
            ASSERT_LT(v, 1.0);
            sum += v;
            sum_sq += v * v;
        }
    }

    const double n = static_cast<double>(k_count);
    const double mean = sum / n;
    const double variance = (sum_sq / n) - (mean * mean);
    EXPECT_NEAR(mean, 0.5, 0.006);
    EXPECT_NEAR(variance, 1.0 / 12.0, 0.004);
}

TEST(PhiloxRandomTest, BoxMullerFloatAndDoubleAreStandardNormal)
{
    constexpr std::size_t k_blocks = 25000;
    const Uint32x2 key = make_key(314159265ull);

    // Float: 2 Box-Muller pairs per block (4 values)
    {
        double sum = 0.0;
        double sum_sq = 0.0;
        double sum_3 = 0.0;
        double sum_4 = 0.0;
        double pair_cov = 0.0;
        const double n = static_cast<double>(k_blocks * 4);

        for (std::size_t b = 0; b < k_blocks; ++b)
        {
            const Uint32x4 r = philox4x32_10(make_counter(b), key);
            const auto p0 = box_muller(uniform_open_float(r.x),
                                       uniform_float(r.y));
            const auto p1 = box_muller(uniform_open_float(r.z),
                                       uniform_float(r.w));

            for (const auto& p : {p0, p1})
            {
                ASSERT_TRUE(std::isfinite(p.first));
                ASSERT_TRUE(std::isfinite(p.second));
                pair_cov += static_cast<double>(p.first) *
                            static_cast<double>(p.second);

                for (const float v : {p.first, p.second})
                {
                    const double d = static_cast<double>(v);
                    const double d2 = d * d;
                    sum += d;
                    sum_sq += d2;
                    sum_3 += d2 * d;
                    sum_4 += d2 * d2;
                }
            }
        }

        const double mean = sum / n;
        const double variance = sum_sq / n;
        const double skewness = sum_3 / n;
        const double kurtosis = sum_4 / n;
        const double pair_corr = pair_cov / static_cast<double>(k_blocks * 2);

        EXPECT_NEAR(mean, 0.0, 0.02);
        EXPECT_NEAR(variance, 1.0, 0.02);
        EXPECT_NEAR(skewness, 0.0, 0.04);
        EXPECT_NEAR(kurtosis, 3.0, 0.12);
        EXPECT_NEAR(pair_corr, 0.0, 0.02);
    }

    // Double: 1 Box-Muller pair per block (2 values)
    {
        double sum = 0.0;
        double sum_sq = 0.0;
        double sum_3 = 0.0;
        double sum_4 = 0.0;
        double pair_cov = 0.0;
        const double n = static_cast<double>(k_blocks * 2);

        for (std::size_t b = 0; b < k_blocks; ++b)
        {
            const Uint32x4 r = philox4x32_10(make_counter(b), key);
            const auto p = box_muller(uniform_open_double(r.x, r.y),
                                      uniform_double(r.z, r.w));

            ASSERT_TRUE(std::isfinite(p.first));
            ASSERT_TRUE(std::isfinite(p.second));
            pair_cov += p.first * p.second;

            for (const double d : {p.first, p.second})
            {
                const double d2 = d * d;
                sum += d;
                sum_sq += d2;
                sum_3 += d2 * d;
                sum_4 += d2 * d2;
            }
        }

        const double mean = sum / n;
        const double variance = sum_sq / n;
        const double skewness = sum_3 / n;
        const double kurtosis = sum_4 / n;
        const double pair_corr = pair_cov / static_cast<double>(k_blocks);

        EXPECT_NEAR(mean, 0.0, 0.025);
        EXPECT_NEAR(variance, 1.0, 0.025);
        EXPECT_NEAR(skewness, 0.0, 0.05);
        EXPECT_NEAR(kurtosis, 3.0, 0.15);
        EXPECT_NEAR(pair_corr, 0.0, 0.025);
    }
}
