# OpenHP-ML on a Raspberry Pi Pico 2 W.
#
# Build (from this folder, with PICO_SDK_PATH set, as for your blink project):
#   cmake -S . -B build && cmake --build build
# Then hold BOOTSEL while plugging in the Pico and copy build/openhp_pico.uf2
# onto the RP2350 drive, or run: picotool load -x build/openhp_pico.uf2

cmake_minimum_required(VERSION 3.13)

# Must come before the SDK import: the board decides the chip (RP2350) and
# the wireless driver.
set(PICO_BOARD pico2_w CACHE STRING "Board type")

include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)

project(openhp_pico C CXX ASM)
set(CMAKE_CXX_STANDARD 20)

pico_sdk_init()

# ---- OpenHP-ML, configured for a microcontroller -----------------------------
# Set before add_subdirectory, so the library's option() calls see them.
set(OPENHP_WITH_THREADS OFF CACHE BOOL "" FORCE)      # no std::thread here
set(OPENHP_WITH_METAL OFF CACHE BOOL "" FORCE)
set(OPENHP_BUILD_TESTS OFF CACHE BOOL "" FORCE)       # the tests use exceptions
set(OPENHP_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(OPENHP_MAX_DIMS 4 CACHE STRING "" FORCE)          # enough for a CNN (N, H, W, C)

# The repository root, two folders up. Its build files go in build/openhp.
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../.. openhp)

# The SDK turns off exceptions and RTTI only for targets that link its
# libraries, so give the library the same flags. Mixing code built with and
# without exceptions would pull in unwinding code and break error handling.
foreach(target openhp openhp_kernels)
    target_compile_options(${target} PRIVATE -fno-exceptions -fno-unwind-tables -fno-rtti)
endforeach()

# ---- The firmware --------------------------------------------------------------
add_executable(openhp_pico main.cpp)
target_link_libraries(openhp_pico
    openhp
    openhp_kernels          # the kernels directly, to time each technique
    pico_stdlib
    pico_cyw43_arch_none    # the Pico 2 W's LED is wired to the wireless chip
)

# printf goes over the USB cable (a serial port on the Mac), not the UART pins.
pico_enable_stdio_usb(openhp_pico 1)
pico_enable_stdio_uart(openhp_pico 0)

pico_add_extra_outputs(openhp_pico)  # makes the .uf2 file