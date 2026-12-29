#![no_std]

use core::ffi::{c_char, c_int, c_uint};

pub const OPENHP_OK: c_int = 0;
pub const OPENHP_ERR_UNAVAILABLE: c_int = 1;
pub const OPENHP_ERR_TOO_LARGE: c_int = 2;
pub const OPENHP_ERR_NO_MEMORY: c_int = 3;
pub const OPENHP_ERR_FAILED: c_int = 4;
pub const OPENHP_IN_PLACE_A: c_uint = 1;
pub const OPENHP_IN_PLACE_B: c_uint = 2;
pub const OPENHP_IN_PLACE_C: c_uint = 4;

pub const OPENHP_BINARY_ADD: c_int = 0;
pub const OPENHP_BINARY_SUB: c_int = 1;
pub const OPENHP_BINARY_MUL: c_int = 2;
pub const OPENHP_BINARY_DIV: c_int = 3;
pub const OPENHP_BINARY_MAX: c_int = 4;
pub const OPENHP_BINARY_MIN: c_int = 5;

pub const OPENHP_UNARY_NEG: c_int = 0;
pub const OPENHP_UNARY_ABS: c_int = 1;
pub const OPENHP_UNARY_EXP: c_int = 2;
pub const OPENHP_UNARY_LOG: c_int = 3;
pub const OPENHP_UNARY_SQRT: c_int = 4;
pub const OPENHP_UNARY_TANH: c_int = 5;
pub const OPENHP_UNARY_SIGMOID: c_int = 6;
pub const OPENHP_UNARY_RELU: c_int = 7;

pub const OPENHP_REDUCE_SUM: c_int = 0;
pub const OPENHP_REDUCE_MAX: c_int = 1;
pub const OPENHP_REDUCE_MIN: c_int = 2;

unsafe extern "C" {
    pub fn openhp_simd_backend() -> *const c_char;

    pub safe fn openhp_matvec_row_block() -> usize;
    pub safe fn openhp_vecmat_row_block() -> usize;

    // ---- f32 ----------------------------------------------------------------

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

    pub safe fn openhp_gemm_workspace_f32(m: usize, n: usize, k: usize) -> usize;
    pub fn openhp_gemm_f32(
        a: *const f32, rsa: usize, csa: usize, b: *const f32, rsb: usize, csb:usize,
        c: *mut f32, ldc: usize, m: usize, n: usize, k: usize, accumulate: c_int, work: *mut f32, 
    );

    pub fn openhp_binary_f32(op: c_int, a: *const f32, sa: usize, b: *const f32, sb: usize, out: *mut f32, n: usize);
    pub fn openhp_unary_f32(op: c_int, x: *const f32, y: *mut f32, n: usize);
    pub fn openhp_reduce_f32(op: c_int, x: *const f32, outer: usize, n: usize, inner: usize, out: *mut f32);

    // ---- f64 ----------------------------------------------------------------

    pub fn openhp_matmul_naive_f64(a: *const f64, b: *const f64, c: *mut f64, m: usize, n: usize, k: usize);
    pub fn openhp_matmul_tiled_f64(a: *const f64, b: *const f64, c: *mut f64, m: usize, n: usize, k: usize);

    pub fn openhp_matvec_scalar_f64(a: *const f64, x: *const f64, y: *mut f64, m: usize, n: usize);
    pub fn openhp_matvec_simd_f64(a: *const f64, x: *const f64, y: *mut f64, m: usize, n: usize);
    pub fn openhp_matvec_blocked_f64(a: *const f64, x: *const f64, y: *mut f64, m: usize, n: usize);
    pub fn openhp_matvec_rows_f64(
        a: *const f64, lda: usize, x: *const f64, y: *mut f64, r0: usize, r1: usize, n: usize,
    );

    pub fn openhp_vecmat_scalar_f64(x: *const f64, a: *const f64, y: *mut f64, m: usize, n: usize);
    pub fn openhp_vecmat_simd_f64(x: *const f64, a: *const f64, y: *mut f64, m: usize, n: usize);
    pub fn openhp_vecmat_blocked_f64(x: *const f64, a: *const f64, y: *mut f64, m: usize, n: usize);
    pub fn openhp_vecmat_cols_f64(
        x: *const f64, a: *const f64, y: *mut f64, m: usize, n: usize, c0: usize, c1: usize,
    );

    pub safe fn openhp_gemm_workspace_f64(m: usize, n: usize, k: usize) -> usize;
    pub fn openhp_gemm_f64(
        a: *const f64, rsa: usize, csa: usize, b: *const f64, rsb: usize, csb: usize,
        c: *mut f64, ldc: usize, m: usize, n: usize, k: usize, accumulate: c_int, work: *mut f64,
    );

    pub fn openhp_binary_f64(op: c_int, a: *const f64, sa: usize, b: *const f64, sb: usize, out: *mut f64, n: usize);
    pub fn openhp_unary_f64(op: c_int, x: *const f64, y: *mut f64, n: usize);
    pub fn openhp_reduce_f64(op: c_int, x: *const f64, outer: usize, n: usize, inner: usize, out: *mut f64);

    // ---- GPU (f32 only) -----------------------------------------------------

    pub safe fn openhp_metal_available() -> c_int;
    pub safe fn openhp_cuda_available() -> c_int;

    pub fn openhp_matmul_metal_f32(
        a: *const f32, b: *const f32, c: *mut f32, m: usize, n: usize, k: usize,
        in_place: c_uint, reason: *mut *const c_char,
    ) -> c_int;
    pub fn openhp_matmul_cuda_f32(
        a: *const f32, b: *const f32, c: *mut f32, m: usize, n: usize, k: usize,
        in_place: c_uint, reason: *mut *const c_char,
    ) -> c_int;
}