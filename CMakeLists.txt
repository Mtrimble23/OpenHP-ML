cmake_minimum_required(VERSION 3.24)  # 3.24: CUDA_ARCHITECTURES native
project(OpenHP-ML VERSION 0.1.0 LANGUAGES CXX)

# The C++ half of OpenHP-ML: the compute kernels, the C API over them and the
# GPU backends (see ARCHITECTURE.md). The library itself is built by Cargo
# (crates/openhp-sys/build.rs); this file builds the same kernels for the
# kernel tests, the kernel benchmarks and the Pico firmware.

# Default to a Debug build when none is given.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

option(OPENHP_BUILD_TESTS "Build the kernel tests" ON)
option(OPENHP_BUILD_BENCHMARKS "Build the kernel benchmarks" ON)
option(OPENHP_SANITIZE "Build with AddressSanitizer and UBSan (not MSVC)" OFF)
option(OPENHP_WITH_METAL "Build the Metal GPU backend (Apple only)" ${APPLE})
option(OPENHP_WITH_CUDA "Build the CUDA GPU backend (needs the CUDA toolkit)" OFF)
option(OPENHP_ENABLE_AVX2 "x86 only: build the CPU kernels with AVX2 + FMA (the binary then needs an AVX2 CPU)" OFF)

# On macOS everything must be built by Apple's Clang: Homebrew's GCC can't
# read Apple's headers (Accelerate), and can't be mixed with the Clang that
# builds the Metal code (two different sanitizer runtimes don't link).
if(APPLE AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR
        "On macOS, build with Apple Clang, not ${CMAKE_CXX_COMPILER_ID}. Delete the "
        "build folder and configure again with -DCMAKE_CXX_COMPILER=clang++ "
        "(in VS Code: 'CMake: Select a Kit' and pick Clang).")
endif()

# Turn on the extra languages before any target is created.
if(OPENHP_WITH_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "OPENHP_WITH_METAL needs macOS")
    endif()
    enable_language(OBJCXX)
endif()
if(OPENHP_WITH_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

# Host-compiler flags. The generator expressions keep them away from nvcc,
# which doesn't understand them.
set(OPENHP_HOST_LANGS "$<COMPILE_LANGUAGE:CXX,OBJCXX>")

if(OPENHP_SANITIZE AND NOT MSVC)
    add_compile_options("$<${OPENHP_HOST_LANGS}:-fsanitize=address,undefined;-fno-omit-frame-pointer>")
    add_link_options(-fsanitize=address,undefined)
endif()

# ---- Warnings ---------------------------------------------------------------
# An INTERFACE target: anything that links it gets these flags.
add_library(openhp_warnings INTERFACE)
if(MSVC)
    target_compile_options(openhp_warnings INTERFACE "$<${OPENHP_HOST_LANGS}:/W4;/permissive->")
else()
    target_compile_options(openhp_warnings INTERFACE
        "$<${OPENHP_HOST_LANGS}:-Wall;-Wextra;-Wpedantic;-Wshadow;-Wconversion;-Wsign-conversion>")
endif()

# ---- The kernels --------------------------------------------------------------
# One library: the CPU kernels, the C API and the GPU backends that are on.
# No heap, no exceptions, no threads, so it also builds for microcontrollers.
add_library(openhp_kernels STATIC
    src/kernels/cpu/matmul_naive.cpp
    src/kernels/cpu/matmul_tiled.cpp
    src/kernels/cpu/gemm.cpp
    src/kernels/cpu/matvec.cpp
    src/kernels/cpu/vecmat.cpp
    src/kernels/cpu/elementwise.cpp
    src/kernels/cpu/reduce.cpp
    src/capi/kernels_c.cpp          # C API: include/openhp/c/kernels.h
    src/capi/gpu_stubs.cpp          # stand-ins for GPU backends that are off
)
# PUBLIC: code built on the kernels includes "openhp/c/kernels.h" (include/)
# or "kernels/kernels.hpp" (src/).
target_include_directories(openhp_kernels PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(openhp_kernels PUBLIC cxx_std_20)
target_link_libraries(openhp_kernels PRIVATE openhp_warnings)
set_target_properties(openhp_kernels PROPERTIES CXX_EXTENSIONS OFF)

# ARM64 always has NEON, so nothing to turn on for Apple Silicon. On x86 the
# default target has no AVX2, and simd.hpp falls back to scalar code unless
# the kernels are built for AVX2.
if(OPENHP_ENABLE_AVX2)
    if(MSVC)
        set(OPENHP_AVX2_FLAGS "/arch:AVX2")
    else()
        set(OPENHP_AVX2_FLAGS "-mavx2;-mfma")
    endif()
    target_compile_options(openhp_kernels PRIVATE "$<${OPENHP_HOST_LANGS}:${OPENHP_AVX2_FLAGS}>")
endif()

if(OPENHP_WITH_METAL)
    target_sources(openhp_kernels PRIVATE src/kernels/metal/matmul_metal.mm)
    set_source_files_properties(src/kernels/metal/matmul_metal.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_compile_definitions(openhp_kernels PRIVATE OPENHP_WITH_METAL=1)
    target_link_libraries(openhp_kernels PUBLIC "-framework Metal" "-framework Foundation")
endif()

if(OPENHP_WITH_CUDA)
    target_sources(openhp_kernels PRIVATE src/kernels/cuda/matmul_tiled.cu)
    target_compile_definitions(openhp_kernels PRIVATE OPENHP_WITH_CUDA=1)
    set_target_properties(openhp_kernels PROPERTIES
        CUDA_STANDARD 17
        CUDA_ARCHITECTURES native)   # build for the GPU in this machine
    target_link_libraries(openhp_kernels PUBLIC CUDA::cudart)
endif()

# ---- Tests ------------------------------------------------------------------
# The Rust tests (cargo test) cover the whole library. These test the kernels
# alone, so a sanitizer build (-DOPENHP_SANITIZE=ON) checks the C++ code for
# out-of-bounds access, which Rust's tools can't see into.
if(OPENHP_BUILD_TESTS)
    enable_testing()
    add_executable(test_kernels tests/test_kernels.cpp)
    target_link_libraries(test_kernels PRIVATE openhp_kernels openhp_warnings)
    add_test(NAME kernels COMMAND test_kernels)
endif()

# ---- Benchmarks -------------------------------------------------------------
# The kernels against the system's BLAS (Accelerate on macOS, OpenBLAS on
# Linux), if CMake finds one.
if(OPENHP_BUILD_BENCHMARKS)
    add_executable(bench_kernels benchmarks/bench_kernels.cpp)
    target_link_libraries(bench_kernels PRIVATE openhp_kernels openhp_warnings)
    find_package(BLAS)
    if(BLAS_FOUND)
        target_link_libraries(bench_kernels PRIVATE BLAS::BLAS)
        target_compile_definitions(bench_kernels PRIVATE OPENHP_HAVE_BLAS=1)
    endif()
endif()