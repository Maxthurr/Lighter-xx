cmake_minimum_required(VERSION 3.27)

project(Lighter
    VERSION 1.0.0
    DESCRIPTION "A lightweight PyTorch-like deep learning framework in C++ and CUDA"
    LANGUAGES CXX
)

# ============================================================
# Build options
# ============================================================

option(LIGHTER_ENABLE_CUDA "Enable the CUDA backend" ON)
option(LIGHTER_BUILD_TESTS "Build unit tests" ON)
option(LIGHTER_BUILD_EXAMPLES "Build example programs" OFF)
option(LIGHTER_ENABLE_NATIVE_ARCH
    "Compile CPU code with -march=native to use the widest available SIMD instructions"
    ON
)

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
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES 0)
set(CMAKE_CXX_USE_RESPONSE_FILE_FOR_INCLUDES 0)

# ============================================================
# Dependencies
# ============================================================

find_package(TBB CONFIG REQUIRED)

# ============================================================
# Memory, autograd, and core libraries
# ============================================================

add_library(lighter_base INTERFACE)

add_library(Lighter::Base ALIAS lighter_base)

target_compile_features(lighter_base INTERFACE cxx_std_23)

target_include_directories(lighter_base
    INTERFACE
        ${PROJECT_SOURCE_DIR}/include
)

add_library(lighter_project_warnings INTERFACE)

target_compile_options(lighter_project_warnings
    INTERFACE
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Werror;-pedantic>"
        "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-Wall,-Wextra,-Werror>"
        "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--Werror=all-warnings>"
)

if (LIGHTER_ENABLE_NATIVE_ARCH)
    add_library(lighter_native_arch INTERFACE)
    target_compile_options(lighter_native_arch
        INTERFACE
            "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-march=native>"
            "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-march=native>"
    )
    target_link_libraries(lighter_base INTERFACE lighter_native_arch)
endif()

add_library(lighter_memory OBJECT
    src/memory/storage.cpp
)

target_link_libraries(lighter_memory
    PUBLIC
        Lighter::Base
    PRIVATE
        lighter_project_warnings
)

add_library(lighter_autograd OBJECT
    src/autograd/grad_mode.cpp
    src/autograd/accumulate_grad.cpp
    src/autograd/engine/autograd_engine.cpp
)

target_include_directories(lighter_autograd
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(lighter_autograd
    PUBLIC
        Lighter::Base
    PRIVATE
        lighter_project_warnings
)

add_library(lighter_core OBJECT
    src/core/tensor.cpp
    src/core/broadcast/broadcast.cpp
)

target_include_directories(lighter_core
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(lighter_core
    PUBLIC
        lighter_memory
    PRIVATE
        lighter_autograd
        lighter_project_warnings
)

add_library(lighter_operations OBJECT
    src/operations/activations.cpp
    src/operations/binary_operations.cpp
    src/operations/combine.cpp
    src/operations/indexing.cpp
    src/operations/linalg.cpp
    src/operations/random.cpp
    src/operations/reductions.cpp
    src/operations/transfer.cpp
    src/operations/unary_operations.cpp
    src/operations/utils.cpp
    src/operations/views.cpp
    src/operations/detail/pre_op.cpp
)

target_include_directories(lighter_operations
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(lighter_operations
    PRIVATE
        lighter_core
        TBB::tbb
        lighter_project_warnings
)

add_library(lighter_nn OBJECT
    src/nn/init.cpp
    src/nn/linear.cpp
    src/nn/module.cpp
    src/nn/optimizers.cpp
    src/nn/sequential.cpp
)

target_include_directories(lighter_nn
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(lighter_nn
    PRIVATE
        lighter_core
        lighter_project_warnings
)

add_library(lighter_data OBJECT
    src/data/mnist.cpp
    src/data/dataloader.cpp
)

target_link_libraries(lighter_data
    PRIVATE
        lighter_core
        lighter_project_warnings
)

# ============================================================
# CPU backend
# ============================================================

add_library(lighter_cpu OBJECT
    src/backends/cpu/allocator.cpp
    src/backends/cpu/fill_memory.cpp
    src/backends/cpu/operations/random.cpp
    src/backends/cpu/strided_copy.cpp
)

target_include_directories(lighter_cpu
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(lighter_cpu
    PUBLIC
        Lighter::Base
        TBB::tbb
    PRIVATE
        lighter_project_warnings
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

    # Compile operation sources with CUDA for proper template instantiation
    set_source_files_properties(
        src/operations/activations.cpp
        src/operations/binary_operations.cpp
        src/operations/combine.cpp
        src/operations/indexing.cpp
        src/operations/linalg.cpp
        src/operations/reductions.cpp
        src/operations/transfer.cpp
        src/operations/unary_operations.cpp
        PROPERTIES LANGUAGE CUDA
    )

    # Compile with relaxed constexpr to allow cuda devices code to call std::array::operator[]
    target_compile_options(lighter_operations PRIVATE
        "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>"
    )

    find_package(CUDAToolkit REQUIRED)

    add_library(lighter_cuda OBJECT
        src/backends/cuda/allocator.cu
        src/backends/cuda/data_transfer.cu
        src/backends/cuda/availability.cu
        src/backends/cuda/fill_memory.cu
        src/backends/cuda/operations/random.cu
        src/backends/cuda/strided_copy.cu
    )

    target_include_directories(lighter_cuda
        PRIVATE
            ${PROJECT_SOURCE_DIR}/src
    )

    target_compile_options(lighter_cuda
        PRIVATE
            "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>"
    )

    target_link_libraries(lighter_cuda
        PUBLIC
            Lighter::Base
        PRIVATE
            lighter_project_warnings
            CUDA::cudart
    )

    set_target_properties(lighter_cuda lighter_operations PROPERTIES
        CUDA_ARCHITECTURES "${LIGHTER_CUDA_ARCHITECTURES}"
    )

endif()

# ============================================================
# CPU-only data transfer
# ============================================================

if (NOT LIGHTER_ENABLE_CUDA)
    target_sources(lighter_cpu PRIVATE
        src/backends/cpu/data_transfer.cpp
    )
endif()

# ============================================================
# Runtime dispatch
# ============================================================

add_library(lighter_runtime OBJECT
    src/memory/allocator.cpp
    src/memory/fill_memory.cpp
    src/memory/strided_copy.cpp
)

target_include_directories(lighter_runtime
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(lighter_runtime
    PUBLIC
        Lighter::Base
        lighter_cpu
    PRIVATE
        lighter_project_warnings
)

target_link_libraries(lighter_core
    PUBLIC
        lighter_runtime
)

target_link_libraries(lighter_memory
    PUBLIC
        lighter_runtime
)

set(LIGHTER_COMPONENT_TARGETS
    lighter_memory
    lighter_autograd
    lighter_core
    lighter_operations
    lighter_nn
    lighter_data
    lighter_cpu
    lighter_runtime
)

if (LIGHTER_ENABLE_CUDA)
    list(APPEND LIGHTER_COMPONENT_TARGETS lighter_cuda)
endif()

set_target_properties(${LIGHTER_COMPONENT_TARGETS} PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

add_library(lighter SHARED)

add_library(Lighter::Lighter ALIAS lighter)

foreach(component_target IN LISTS LIGHTER_COMPONENT_TARGETS)
    target_sources(lighter PRIVATE "$<TARGET_OBJECTS:${component_target}>")
endforeach()

target_link_libraries(lighter
    PUBLIC
        Lighter::Base
    PRIVATE
        TBB::tbb
)

if (LIGHTER_ENABLE_CUDA)
    target_compile_definitions(lighter_operations PRIVATE LIGHTER_ENABLE_CUDA)
    target_compile_definitions(lighter_runtime PRIVATE LIGHTER_ENABLE_CUDA)
    target_link_libraries(lighter PRIVATE CUDA::cudart)
endif()

# ============================================================
# Tests
# ============================================================

if (LIGHTER_BUILD_TESTS)
    enable_testing()

    file(GLOB_RECURSE LIGHTER_TEST_SOURCES CONFIGURE_DEPENDS
        "${PROJECT_SOURCE_DIR}/tests/*.cpp"
    )

    if (LIGHTER_TEST_SOURCES)
        find_package(GTest CONFIG REQUIRED)

        add_executable(lighter_tests
            ${LIGHTER_TEST_SOURCES}
        )

        target_compile_definitions(lighter_tests
            PRIVATE
                LIGHTER_ENABLE_TEST_ACCESS
        )

        target_link_libraries(lighter_tests
            PRIVATE
                Lighter::Lighter
                GTest::gtest_main
                lighter_project_warnings
        )

        target_include_directories(lighter_tests
            PRIVATE
                ${PROJECT_SOURCE_DIR}/src
        )

        if (LIGHTER_ENABLE_CUDA)
            target_compile_definitions(lighter_tests PRIVATE LIGHTER_ENABLE_CUDA)
            target_link_libraries(lighter_tests PRIVATE CUDA::cudart)
        endif()

        include(GoogleTest)
        gtest_discover_tests(lighter_tests)

        if (LIGHTER_ENABLE_CUDA)
            add_test(
                NAME TensorTest.CUDAUnavailable
                COMMAND lighter_tests
                    --gtest_filter=TensorTest.RejectsCUDAWhenNoDeviceIsAvailable
            )
            set_tests_properties(TensorTest.CUDAUnavailable PROPERTIES
                ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1"
            )
        endif()
    else()
        message(STATUS "No test sources found. Skipping test target.")
    endif()

endif()

# ============================================================
# Examples
# ============================================================

if (LIGHTER_BUILD_EXAMPLES)
    add_executable(lighter_mnist
        examples/mnist/mnist.cpp
    )

    target_link_libraries(lighter_mnist
        PRIVATE
            Lighter::Lighter
            lighter_project_warnings
    )
endif()
