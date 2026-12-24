#pragma once

/**
 * @def LIGHTER_HOST_DEVICE
 * @brief Expands to CUDA host/device qualifiers when compiled with CUDA, and
 *        to nothing otherwise.
 */
#if defined(__CUDACC__)
#define LIGHTER_HOST_DEVICE __host__ __device__
#else
#define LIGHTER_HOST_DEVICE
#endif

/**
 * @def LIGHTER_RESTRICT
 * @brief Expands to the compiler's pointer-aliasing qualifier (`__restrict__`
 *        or `__restrict`), or to nothing if unsupported.
 */
#if defined(__CUDACC__) || defined(__GNUC__) || defined(__clang__)
#define LIGHTER_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define LIGHTER_RESTRICT __restrict
#else
#define LIGHTER_RESTRICT
#endif

/**
 * @def LIGHTER_MAX_DIMS
 * @brief Fixed dimension capacity used by tensor offset calculations.
 */
#define LIGHTER_MAX_DIMS 64
