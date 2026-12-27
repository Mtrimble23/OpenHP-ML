//! Safe wrapper over the C++ kernels: the only place the crate class them.

use core::ffi::{CStr, c_char};

use openhp_sys as sys;

use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub (crate) enum Technique {
    Scalar,
    Simd,
    Blocked,
}

pub (crate) fn matvec(technique: Technique, a: &[f32], x: &[f32], y: &mut [f32]) {
    let (m, n) = (y.len(), x.len());
    assert_eq!(a.len(), m * n, "matvec: matrix size");
    let kernel = match technique {
        Technique::Scalar => sys::openhp_matvec_scalar_f32,
        Technique::Simd => sys::openhp_matvec_simd_f32,
        Technique::Blocked => sys::openhp_matvec_blocked_f32,
    };
    // SAFETY: a holds M*N floats, x N and y M (checked above).
    unsafe { kernel(a.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m, n) };
}

pub(crate) fn vecmat(technique: Technique, x: &[f32], a: &[f32], y: &mut [f32]) {
    let (m, n) = (x.len(), y.len());
    assert_eq!(a.len(), m * n, "vecmat: matrix size");
    let kernel = match technique {
        Technique::Scalar => sys::openhp_vecmat_scalar_f32,
        Technique::Simd => sys::openhp_vecmat_simd_f32,
        Technique::Blocked => sys::openhp_vecmat_blocked_f32,
    };
    // SAFETY: a holds M*N floats, x M and y N (checked above).
    unsafe { kernel(x.as_ptr(), a.as_ptr(), y.as_mut_ptr(), m, n) };
}

#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn matvec_rows(a: &[f32], lda: usize, x: &[f32], y: &mut [f32]) {
    let (rows, n) = (y.len(), x.len());
    assert!(n <= lda, "matvec_rows: row longer than its stride");
    if rows > 0 {
        assert!(a.len() >= (rows - 1) * lda + n, "matvec_rows: matrix too short");
    }
    // SAFETY: rows r < y.len() of A start at r * lda and use n <= lda floats,
    // all inside a (checked above); x holds n floats and y rows.
    unsafe { sys::openhp_matvec_rows_f32(a.as_ptr(), lda, x.as_ptr(), y.as_mut_ptr(), 0, rows, n) };
}

#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn vecmat_cols(x: &[f32], a: &[f32], lda: usize, y: &mut [f32]) {
    let (m, cols) = (x.len(), y.len());
    assert!(cols <= lda, "vecmat_cols: row longer than its stride");
    if m > 0 {
        assert!(a.len() >= (m - 1) * lda + cols, "vecmat_cols: matrix too short");
    }
    // SAFETY: as for matvec_rows. The kernel uses its N argument (lda here)
    // only as the row stride, and writes y[0..cols].
    unsafe { sys::openhp_vecmat_cols_f32(x.as_ptr(), a.as_ptr(), y.as_mut_ptr(), m, lda, 0, cols) };
}

pub(crate) fn matmul(tiled: bool, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    assert!(a.len() == m * k && b.len() == k * n && c.len() == m * n, "matmul: matrix sizes");
    let kernel = if tiled { sys::openhp_matmul_tiled_f32 } else { sys::openhp_matmul_naive_f32 };
    // SAFETY: the sizes were checked above.
    unsafe { kernel(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m, n, k) };
}

pub(crate) fn simd_backend() -> &'static str {
    // SAFETY: the C function returns a pointer to a static, NUL-terminated
    // string literal (simd::kName), valid for the whole program.
    let name = unsafe { core::ffi::CStr::from_ptr(sys::openhp_simd_backend()) };
    name.to_str().unwrap_or("unknown")
}

#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn matvec_row_block() -> usize {
    sys::openhp_matvec_row_block()
}

#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn vecmat_row_block() -> usize {
    sys::openhp_vecmat_row_block()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gpu {
    Metal,
    Cuda,
}

impl Gpu {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Gpu::Metal => "Metal",
            Gpu::Cuda => "CUDA",
        }
    }

    pub(crate) fn available(self) -> bool {
        match self {
            Gpu::Metal => sys::openhp_metal_available() != 0,
            Gpu::Cuda => sys::openhp_cuda_available() != 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct InPlace {
    pub a: bool,
    pub b: bool,
    pub c: bool,
}

#[expect(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) unsafe fn matmul_gpu(
    gpu: Gpu, a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, in_place: InPlace,
) -> Result<()> {
    assert!(a.len() == m * k && b.len() == k * n && c.len() == m * n, "matmul: matrix sizes");
    let kernel = match gpu {
        Gpu::Metal => sys::openhp_matmul_metal_f32,
        Gpu::Cuda => sys::openhp_matmul_cuda_f32,
    };
    let flags = (if in_place.a { sys::OPENHP_IN_PLACE_A } else { 0 })
        | (if in_place.b { sys::OPENHP_IN_PLACE_B } else { 0 })
        | (if in_place.c { sys::OPENHP_IN_PLACE_C } else { 0 });
    let mut reason: *const c_char = core::ptr::null();
    let status = unsafe { kernel(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m, n, k, flags, &mut reason) };
    let backend = gpu.name();
    match status {
        sys::OPENHP_OK => Ok(()),
        sys::OPENHP_ERR_UNAVAILABLE => Err(Error::BackendUnavailable { backend }),
        _ if reason.is_null() => Err(Error::Backend { backend, reason: "unknown error" }),
        _ => {
            let text: &'static CStr = unsafe { CStr::from_ptr(reason) };
            Err(Error::Backend { backend, reason: text.to_str().unwrap_or("unknown error") })
        }
    }
}