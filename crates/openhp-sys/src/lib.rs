#![no_std]

use core::ffi::c_char;

unsafe extern "C" {
    pub fn openhp_simd_backend() -> *const c_char;

    pub fn openhp_matmul_naive_f32(a: *const f32, b: *const f32, c: *mut f32, m: usize, n: usize, k: usize);
    pub fn openhp_matmul_tiled_f32(a: *const f32, b: *const f32, c: *mut f32, m: usize, n: usize, k: usize);

    pub fn openhp_matvec_scalar_f32(a: *const f32, x: *const f32, y: *mut f32, m: usize, n: usize);
    pub fn openhp_matvec_simd_f32(a: *const f32, x: *const f32, y: *mut f32, m: usize, n: usize);
    pub fn openhp_matvec_blocked_f32(a: *const f32, x: *const f32, y: *mut f32, m: usize, n: usize);
    pub fn openhp_matvec_rows_f32(
        a: *const f32, lda: usize, x: *const f32, y: *mut f32, r0: usize, r1: usize, n: usize,
    );

    pub fn openhp_vecmat_scalar_f32(x: *const f32, a: *const f32, y: *mut f32, m: usize, n: usize);
    pub fn openhp_vecmat_simd_f32(x: *const f32, a: *const f32, y: *mut f32, m: usize, n: usize);
    pub fn openhp_vecmat_blocked_f32(x: *const f32, a: *const f32, y: *mut f32, m: usize, n: usize);
    pub fn openhp_vecmat_cols_f32(
        x: *const f32, a: *const f32, y: *mut f32, m: usize, n: usize, c0: usize, c1: usize,
    );

    pub safe fn openhp_matvec_row_block() -> usize;
    pub safe fn openhp_vecmat_row_block() -> usize;
}