cmake_minimum_required(VERSION 3.20)
project(OpenHP-ML VERSION 0.1.0 LANGUAGES CXX)

# Default to a Debug build when none is given.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

option(OPENHP_BUILD_TESTS "Build the test executables" ON)
option(OPENHP_SANITIZE "Build with AddressSanitizer and UBSan (not MSVC)" OFF)
option(OPENHP_WITH_METAL "Build the Metal GPU backend (Apple only)" ${APPLE})
option(OPENHP_WITH_CUDA "Build the CUDA GPU backend (needs the CUDA toolkit)" OFF)
option(OPENHP_BUILD_BENCHMARKS "Build the benchmark executables" ON)
option(OPENHP_ENABLE_AVX2 "x86 only: build SIMD kernels with AVX2 + FMA (the binary then needs an AVX2 CPU)" OFF)
option(OPENHP_WITH_THREADS "Build the thread pool and multithreaded kernels (OFF for microcontrollers)" ON)
set(OPENHP_MAX_DIMS 16 CACHE STRING "Most dimensions a Tensor can have (4-6 saves memory on microcontrollers)")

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

# ---- Library ----------------------------------------------------------------
# Three targets, one per layer, so a microcontroller build can take only what
# it can run:
#   openhp_config   settings every target must agree on (header-only)
#   openhp_kernels  layer 1: compute kernels. No heap, exceptions or threads.
#   openhp          layers 2-3: Tensor, ops, the thread pool, GPU backends

add_library(openhp_config INTERFACE)
target_include_directories(openhp_config INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(openhp_config INTERFACE cxx_std_20)
# Changes sizeof(Tensor), so everything that includes the headers needs the
# same value: an INTERFACE definition reaches every target that links this.
target_compile_definitions(openhp_config INTERFACE OPENHP_MAX_DIMS=${OPENHP_MAX_DIMS})

add_library(openhp_kernels STATIC
    src/kernels/cpu/matmul_naive.cpp
    src/kernels/cpu/matmul_tiled.cpp
    src/kernels/cpu/matvec.cpp
    src/kernels/cpu/vecmat.cpp
    src/capi/kernels_c.cpp
)
# PUBLIC src: code built on the kernels (the library, a Pico runtime)
# includes "kernels/kernels.hpp".
target_include_directories(openhp_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(openhp_kernels PUBLIC openhp_config PRIVATE openhp_warnings)
set_target_properties(openhp_kernels PROPERTIES CXX_EXTENSIONS OFF)

add_library(openhp
    src/core/error.cpp
    src/core/storage.cpp
    src/ops/gemv.cpp
    src/ops/matmul.cpp
)
add_library(openhp::openhp ALIAS openhp)
target_include_directories(openhp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(openhp PUBLIC openhp_config PRIVATE openhp_kernels openhp_warnings)
set_target_properties(openhp PROPERTIES CXX_EXTENSIONS OFF)

if(OPENHP_WITH_THREADS)
    target_sources(openhp PRIVATE
        src/parallel/thread_pool.cpp
        src/parallel/gemv_parallel.cpp
    )
    target_compile_definitions(openhp PRIVATE OPENHP_WITH_THREADS=1)
    # The platform's thread library (pthreads on Linux).
    find_package(Threads REQUIRED)
    target_link_libraries(openhp PRIVATE Threads::Threads)
endif()

# ARM64 always has NEON, so nothing to turn on for Apple Silicon. On x86 the
# default target has no AVX2, and simd.hpp falls back to scalar code unless
# the SIMD kernel files are built for AVX2.
if(OPENHP_ENABLE_AVX2)
    if(MSVC)
        set(OPENHP_AVX2_FLAGS "/arch:AVX2")
    else()
        set(OPENHP_AVX2_FLAGS "-mavx2;-mfma")
    endif()
    set_source_files_properties(src/kernels/cpu/matvec.cpp src/kernels/cpu/vecmat.cpp
        PROPERTIES COMPILE_OPTIONS "${OPENHP_AVX2_FLAGS}")
endif()

target_sources(openhp PRIVATE src/capi/gpu_stubs.cpp)

if(OPENHP_WITH_METAL)
    target_sources(openhp PRIVATE src/kernels/metal/matmul_metal.mm)
    set_source_files_properties(src/kernels/metal/matmul_metal.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_compile_definitions(openhp PRIVATE OPENHP_WITH_METAL=1)
    target_link_libraries(openhp PRIVATE "-framework Metal" "-framework Foundation")
endif()

if(OPENHP_WITH_CUDA)
    target_sources(openhp PRIVATE src/kernels/cuda/matmul_tiled.cu)
    target_compile_definitions(openhp PRIVATE OPENHP_WITH_CUDA=1)
    set_target_properties(openhp PROPERTIES
        CUDA_STANDARD 20
        CUDA_ARCHITECTURES native)   # build for the GPU in this machine
    target_link_libraries(openhp PRIVATE CUDA::cudart)
endif()

# ---- Tests ------------------------------------------------------------------
if(OPENHP_BUILD_TESTS)
    enable_testing()

    add_executable(test_tensor tests/test_tensor.cpp)
    target_link_libraries(test_tensor PRIVATE openhp::openhp openhp_warnings)
    add_test(NAME tensor COMMAND test_tensor)

    add_executable(test_matmul tests/test_matmul.cpp)
    target_link_libraries(test_matmul PRIVATE openhp::openhp openhp_warnings)
    add_test(NAME matmul COMMAND test_matmul)

    add_executable(test_gemv tests/test_gemv.cpp)
    target_link_libraries(test_gemv PRIVATE openhp::openhp openhp_warnings)
    add_test(NAME gemv COMMAND test_gemv)
endif()

# ---- Benchmarks -------------------------------------------------------------
if(OPENHP_BUILD_BENCHMARKS)
    add_executable(bench_gemv benchmarks/bench_gemv.cpp)
    target_link_libraries(bench_gemv PRIVATE openhp::openhp openhp_warnings)
endif()