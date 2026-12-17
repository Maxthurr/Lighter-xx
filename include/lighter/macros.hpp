#pragma once

#if defined(__CUDACC__)
#define LIGHTER_HOST_DEVICE __host__ __device__
#else
#define LIGHTER_HOST_DEVICE
#endif

#define LIGHTER_MAX_DIMS 64
