#include <cmath>
#include <cstdio>

#include "hardware/clocks.h"
#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"
#include "pico/cyw43_arch.h"
#include "pico/stdlib.h"

namespace {

constexpr std::size_t kM = 128;
constexpr std::size_t kN = 128;

float A[kM * kN];
float x_n[kN];
float x_m[kM];
float y[kN > kM ? kN : kM];

void set_led(bool on) { cyw43_arch_gpio_put(CYW43_WL_GPIO_LED_PIN, on); }

double max_error_matvec() {
    double worst = 0.0;
    for (std::size_t i = 0; i < kM; ++i) {
        double ref = 0.0;
        for (std::size_t j = 0; j < kN; ++j) ref += double(A[i * kN + j]) * double(x_n[j]);
        worst = std::fmax(worst, std::fabs(double(y[i]) - ref));
    }
    return worst;
}
double max_error_vecmat() {
    double worst = 0.0;
    for (std::size_t j = 0; j < kN; ++j) {
        double ref = 0.0;
        for (std::size_t i = 0; i < kM; ++i) ref += double(x_m[i]) * double(A[i * kN + j]);
        worst = std::fmax(worst, std::fabs(double(y[j]) - ref));
    }
    return worst;
}

using Kernel = void (*)(const float*, const float*, float*, std::size_t, std::size_t);

void time_kernel(const char* name, Kernel kernel, const float* first, const float* second,
                  double (*max_error)()) {
    constexpr int reps = 50;
    kernel(first, second, y, kM, kN);
    const uint64_t t0 = time_us_64();
    for (int r = 0; r < reps; ++r) kernel(first, second, y, kM, kN);
    const uint64_t us = time_us_64() - t0;

    const double flops = 2.0 * double(kM) * double(kN) * reps;
    std::printf(" %-8s % 7.1f MFLOPS/s  %7.1f us/call  max error %.2e\n", name,
                flops / double(us), double(us) / reps, max_error());
}

} //namespace

int main() {
    stdio_init_all();
    if (cyw43_arch_init() != 0) {
        std::printf("wireless chip (LED) init failed \n");
        return 1;
    }

    while (!stdio_usb_connected()) {
        set_led(true);
        sleep_ms(100);
        set_led(false);
        sleep_ms(400);
    }
    set_led(true);

    for (std::size_t i = 0; i < kM * kN; ++i) A[i] = float(int(i % 17) - 8) * 0.125f;
    for (std::size_t j = 0; j < kN; ++j) x_n[j] = float(int(j % 7) - 3) * 0.25f;
    for (std::size_t i = 0; i < kM; ++i) x_m[i] = float(int(i % 5) - 2) * 0.5f;

    std::printf("\nOpenHP-ML on Pico 2 W: RP2350 Cortex-M33 at %lu MHz, SIMD backend: %s\n",
                static_cast<unsigned long>(clock_get_hz(clk_sys) / 1000000),
                openhp::kernels::simd::kName);

    std::printf("y = A x, A is %zu x %zu\n", kM, kN);
    time_kernel("scalar", openhp::kernels::matvec_scalar<float>, A, x_n, max_error_matvec);
    time_kernel("simd", openhp::kernels::matvec_simd<float>, A, x_n, max_error_matvec);
    time_kernel("blocked", openhp::kernels::matvec_blocked<float>, A, x_n, max_error_matvec);

    std::printf("y = x A\n");
    time_kernel("scalar", openhp::kernels::vecmat_scalar<float>, x_m, A, max_error_vecmat);
    time_kernel("simd", openhp::kernels::vecmat_simd<float>, x_m, A, max_error_vecmat);
    time_kernel("blocked", openhp::kernels::vecmat_blocked<float>, x_m, A, max_error_vecmat);

    std::printf("done\n");
    for (;;) {  // slow blink: finished
        set_led(true);
        sleep_ms(1000);
        set_led(false);
        sleep_ms(1000);
    }
}