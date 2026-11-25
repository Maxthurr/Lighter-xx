cmake_minimum_required(VERSION 3.27)

project(Lighter
    VERSION 0.1.0
    DESCRIPTION "A lightweight PyTorch-like deep learning framework in C++ and CUDA"
    LANGUAGES CXX
)

# ============================================================
# Build options
# ============================================================

option(LIGHTER_ENABLE_CUDA "Enable the CUDA backend" ON)
option(LIGHTER_BUILD_TESTS "Build unit tests" ON)

set(LIGHTER_CUDA_ARCHITECTURES native CACHE STRING
    "CUDA architectures to compile for (e.g. native, 86, or 86;89)"
)

# ============================================================
# C++ configuration
# ============================================================

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================
# Dependencies
# ============================================================

find_package(TBB CONFIG REQUIRED)

# ============================================================
# Core library
# ============================================================

add_library(lighter_core INTERFACE)

add_library(Lighter::Core ALIAS lighter_core)

target_compile_features(lighter_core INTERFACE cxx_std_23)

target_include_directories(lighter_core
    INTERFACE
        ${PROJECT_SOURCE_DIR}/include
)

# ============================================================
# CPU backend
# ============================================================

add_library(lighter_cpu INTERFACE)

add_library(Lighter::CPU ALIAS lighter_cpu)

target_link_libraries(lighter_cpu
    INTERFACE
        lighter_core
        TBB::tbb
)

# ============================================================
# CUDA backend
# ============================================================

if (LIGHTER_ENABLE_CUDA)

    include(CheckLanguage)
    check_language(CUDA)

    if (NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR
            "CUDA was enabled, but no CUDA compiler was found. "
            "Set LIGHTER_ENABLE_CUDA=OFF to build without CUDA."
        )
    endif()

    set(CMAKE_CUDA_STANDARD 23)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    enable_language(CUDA)

    # Add CUDA sources here as the backend is implemented.
    set(LIGHTER_CUDA_SOURCES
        # src/cuda/kernels/...
    )

    if (LIGHTER_CUDA_SOURCES)
        add_library(lighter_cuda STATIC
            ${LIGHTER_CUDA_SOURCES}
        )

        add_library(Lighter::CUDA ALIAS lighter_cuda)

        target_link_libraries(lighter_cuda
            PUBLIC
                lighter_core
                CUDA::cudart
        )

        find_package(CUDAToolkit REQUIRED)

        target_include_directories(lighter_cuda
            PUBLIC
                ${PROJECT_SOURCE_DIR}/include
        )

        set_target_properties(lighter_cuda PROPERTIES
            CUDA_ARCHITECTURES "${LIGHTER_CUDA_ARCHITECTURES}"
        )
    endif()

endif()

# ============================================================
# Tests
# ============================================================

if (LIGHTER_BUILD_TESTS)
    enable_testing()

    find_package(GTest CONFIG REQUIRED)

    file(GLOB_RECURSE LIGHTER_TEST_SOURCES CONFIGURE_DEPENDS
        "${PROJECT_SOURCE_DIR}/tests/*.cpp"
    )

    if (LIGHTER_TEST_SOURCES)
        add_executable(lighter_tests
            ${LIGHTER_TEST_SOURCES}
        )

        target_link_libraries(lighter_tests
            PRIVATE
                Lighter::Core
                Lighter::CPU
                GTest::gtest_main
        )

        include(GoogleTest)
        gtest_discover_tests(lighter_tests)
    else()
        message(STATUS "No test sources found. Skipping test target.")
    endif()

endif()
