cmake_minimum_required(VERSION 3.20)
project(OpenHP-ML VERSION 0.1.0 LANGUAGES CXX)

# Default to a Debug build when none is given.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

option(OPENHP_BUILD_TESTS "Build the test executables" ON)
option(OPENHP_SANITIZE "Build with AddressSanitizer and UBSan (not MSVC)" OFF)

if(OPENHP_SANITIZE AND NOT MSVC)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

# ---- Warnings ---------------------------------------------------------------
# An INTERFACE target: anything that links it gets these flags.
add_library(openhp_warnings INTERFACE)
if(MSVC)
    target_compile_options(openhp_warnings INTERFACE /W4 /permissive-)
else()
    target_compile_options(openhp_warnings INTERFACE
        -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)
endif()

# ---- Library ----------------------------------------------------------------
add_library(openhp
    src/core/storage.cpp
)
add_library(openhp::openhp ALIAS openhp)

target_include_directories(openhp
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include   # public headers: <openhp/...>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src       # private headers for the library only
)
target_compile_features(openhp PUBLIC cxx_std_20)
set_target_properties(openhp PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(openhp PRIVATE openhp_warnings)

# ---- Tests ------------------------------------------------------------------
if(OPENHP_BUILD_TESTS)
    enable_testing()

    add_executable(test_tensor tests/test_tensor.cpp)
    target_link_libraries(test_tensor PRIVATE openhp::openhp openhp_warnings)
    add_test(NAME tensor COMMAND test_tensor)
endif()