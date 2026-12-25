/**
 * @file random.hpp
 * @brief Shared host/device Philox4x32-10 PRNG and distribution helpers.
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <lighter/macros.hpp>
#include <limits>
#include <numbers>

namespace lighter::random
{
    /** @brief Four 32-bit unsigned integers used as Philox counter/output. */
    struct Uint32x4
    {
        std::uint32_t x, y, z, w;
    };

    /** @brief Two 32-bit unsigned integers used as a 64-bit Philox key. */
    struct Uint32x2
    {
        std::uint32_t x, y;
    };

    /** @brief Simple host/device pair returned by @ref box_muller. */
    template <typename T> struct Pair
    {
        T first, second;
    };

    namespace detail
    {
        /** @brief Standard Random123 Philox4x32-10 round multiplier 0. */
        inline constexpr std::uint32_t philox_m0 = 0xD2511F53u;
        /** @brief Standard Random123 Philox4x32-10 round multiplier 1. */
        inline constexpr std::uint32_t philox_m1 = 0xCD9E8D57u;
        /** @brief Weyl key-schedule constant 0 (golden ratio conjugate). */
        inline constexpr std::uint32_t philox_w0 = 0x9E3779B9u;
        /** @brief Weyl key-schedule constant 1 (`sqrt(3) - 1`). */
        inline constexpr std::uint32_t philox_w1 = 0xBB67AE85u;

        /**
         * @brief Computes both the upper and lower 32-bit halves of `a * b`.
         * @param a First 32-bit operand.
         * @param b Second 32-bit operand.
         * @param hi Receives bits `[63..32]` of the product.
         * @param lo Receives bits `[31..0]` of the product.
         */
        LIGHTER_HOST_DEVICE inline void mulhilo32(std::uint32_t a,
                                                  std::uint32_t b,
                                                  std::uint32_t& hi,
                                                  std::uint32_t& lo) noexcept
        {
#if defined(__CUDA_ARCH__)
            hi = __umulhi(a, b);
            lo = a * b;
#else
            const std::uint64_t p = static_cast<std::uint64_t>(a) * b;
            hi = static_cast<std::uint32_t>(p >> 32);
            lo = static_cast<std::uint32_t>(p);
#endif
        }

        /**
         * @brief Returns the exact power-of-two scale `2^(-digits)` for @p T.
         *
         * Scaling an integer in `[0, 2^digits)` by this factor produces evenly
         * spaced values strictly in `[0, 1)` without rounding up to `1`.
         */
        template <typename T>
        LIGHTER_HOST_DEVICE constexpr T unit_scale() noexcept
        {
            constexpr int mantissa_bits = std::numeric_limits<T>::digits;
            return T{1} / static_cast<T>(std::uint64_t{1} << mantissa_bits);
        }

        /**
         * @brief Packs two 32-bit words into a 53-bit integer for `double`.
         *
         * Keeps all 32 bits of @p x in positions `[52..21]` and the top 21 bits
         * of @p y in positions `[20..0]`.
         */
        LIGHTER_HOST_DEVICE constexpr std::uint64_t
        pack_double_bits(std::uint32_t x, std::uint32_t y) noexcept
        {
            return (static_cast<std::uint64_t>(x) << 21) ^ (y >> 11);
        }
    } // namespace detail

    /**
     * @brief Returns how many values of type @p T one Philox block produces.
     *
     * A block yields 4 `uint32_t` words: 4 `float`s or 2 `double`s.
     */
    template <typename T>
    LIGHTER_HOST_DEVICE constexpr std::size_t elements_per_block() noexcept
    {
        return sizeof(T) == sizeof(double) ? 2 : 4;
    }

    /**
     * @brief Builds a 128-bit Philox counter from a 64-bit block index.
     * @param block Linear block index (`offset + block_idx`).
     * @return Counter `{block_lo, block_hi, 0, 0}`.
     */
    LIGHTER_HOST_DEVICE constexpr Uint32x4
    make_counter(std::uint64_t block) noexcept
    {
        return {static_cast<std::uint32_t>(block),
                static_cast<std::uint32_t>(block >> 32), 0u, 0u};
    }

    /**
     * @brief Builds a 64-bit Philox key from a 64-bit seed.
     * @param seed RNG seed.
     * @return Key `{seed_lo, seed_hi}`.
     */
    LIGHTER_HOST_DEVICE constexpr Uint32x2 make_key(std::uint64_t seed) noexcept
    {
        return {static_cast<std::uint32_t>(seed),
                static_cast<std::uint32_t>(seed >> 32)};
    }

    /**
     * @brief Runs 10 rounds of the Philox4x32-10 counter-based PRNG.
     * @param counter 128-bit block counter.
     * @param key 64-bit seed key.
     * @return Four statistically independent 32-bit unsigned integers.
     */
    LIGHTER_HOST_DEVICE inline Uint32x4 philox4x32_10(Uint32x4 counter,
                                                      Uint32x2 key) noexcept
    {
        for (int r = 0; r < 10; ++r)
        {
            std::uint32_t hi0 = 0;
            std::uint32_t lo0 = 0;
            std::uint32_t hi1 = 0;
            std::uint32_t lo1 = 0;

            detail::mulhilo32(detail::philox_m0, counter.x, hi0, lo0);
            detail::mulhilo32(detail::philox_m1, counter.z, hi1, lo1);

            counter = {hi1 ^ counter.y ^ key.x, lo1, hi0 ^ counter.w ^ key.y,
                       lo0};

            key.x += detail::philox_w0;
            key.y += detail::philox_w1;
        }

        return counter;
    }

    /**
     * @brief Maps a 32-bit word to a uniform `float` in `[0, 1)`.
     * @param x Random 32-bit unsigned integer.
     */
    LIGHTER_HOST_DEVICE inline float uniform_float(std::uint32_t x) noexcept
    {
        constexpr int shift = 32 - std::numeric_limits<float>::digits;
        return static_cast<float>(x >> shift) * detail::unit_scale<float>();
    }

    /**
     * @brief Maps two 32-bit words to a uniform `double` in `[0, 1)`.
     * @param x First random 32-bit unsigned integer.
     * @param y Second random 32-bit unsigned integer.
     */
    LIGHTER_HOST_DEVICE inline double uniform_double(std::uint32_t x,
                                                     std::uint32_t y) noexcept
    {
        return static_cast<double>(detail::pack_double_bits(x, y)) *
               detail::unit_scale<double>();
    }

    /**
     * @brief Maps a 32-bit word to a uniform `float` in `(0, 1]`.
     *
     * Every step in `[2^-24, 1]` is exact (no round-to-even bias). Safe to pass
     * as `u1` to @ref box_muller since `log(u1)` cannot hit `-inf`.
     */
    LIGHTER_HOST_DEVICE inline float
    uniform_open_float(std::uint32_t x) noexcept
    {
        constexpr int shift = 32 - std::numeric_limits<float>::digits;
        return static_cast<float>((x >> shift) + 1u) *
               detail::unit_scale<float>();
    }

    /**
     * @brief Maps two 32-bit words to a uniform `double` in `(0, 1]`.
     *
     * Every step in `[2^-53, 1]` is exact (no round-to-even bias). Safe to pass
     * as `u1` to @ref box_muller since `log(u1)` cannot hit `-inf`.
     */
    LIGHTER_HOST_DEVICE inline double
    uniform_open_double(std::uint32_t x, std::uint32_t y) noexcept
    {
        return static_cast<double>(detail::pack_double_bits(x, y) + 1u) *
               detail::unit_scale<double>();
    }

    /**
     * @brief Transforms two independent uniforms into two standard normals.
     * @param u1 Uniform sample strictly in `(0, 1)`.
     * @param u2 Uniform sample in `[0, 1)` or `(0, 1)`.
     * @return Pair of independent samples from `N(0, 1)`.
     */
    template <typename T>
    LIGHTER_HOST_DEVICE inline Pair<T> box_muller(T u1, T u2) noexcept
    {
        constexpr T two_pi = T{2} * std::numbers::pi_v<T>;
        const T radius = std::sqrt(T{-2} * std::log(u1));
        const T theta = two_pi * u2;
        return {radius * std::cos(theta), radius * std::sin(theta)};
    }
} // namespace lighter::random
