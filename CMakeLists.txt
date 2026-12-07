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
add_library(openhp
    src/core/storage.cpp
    src/ops/matmul.cpp
    src/kernels/cpu/matmul_naive.cpp
    src/kernels/cpu/matmul_tiled.cpp
)
add_library(openhp::openhp ALIAS openhp)

target_include_directories(openhp
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include   # public headers: <openhp/...>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src       # private headers for the library only
)
target_compile_features(openhp PUBLIC cxx_std_20)
set_target_properties(openhp PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(openhp PRIVATE openhp_warnings)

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
endif()