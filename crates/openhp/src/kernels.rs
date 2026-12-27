//! Safe wrapper over the C++ kernels: the only place the crate class them.

use core::ffi::{CStr, c_char, c_int, c_uint};

use openhp_sys as sys;

use crate::{Error, Float, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub (crate) enum Technique {
    Scalar = 0,
    Simd = 1,
    Blocked = 2,
}

type MatmulFn<T> = unsafe extern "C" fn(*const T, *const T, *mut T, usize, usize, usize);
type GemvFn<T> = unsafe extern "C" fn(*const T, *const T, *mut T, usize, usize);
type RowsFn<T> = unsafe extern "C" fn(*const T, usize, *const T, *mut T, usize, usize, usize);
type ColsFn<T> = unsafe extern "C" fn(*const T, *const T, *mut T, usize, usize, usize, usize);
type GpuMatmulFn<T> =
    unsafe extern "C" fn(*const T, *const T, *mut T, usize, usize, usize, c_uint, *mut *const c_char) -> c_int;

pub struct Kernels<T: 'static> {
    matmul_naive: MatmulFn<T>,
    matmul_tiled: MatmulFn<T>,
    matvec: [GemvFn<T>; 3],
    matvec_rows: RowsFn<T>,
    vecmat: [GemvFn<T>; 3],
    vecmat_cols: ColsFn<T>,
    metal: Option<GpuMatmulFn<T>>,
    cuda: Option<GpuMatmulFn<T>>,
}

pub(crate) static F32: Kernels<f32> = Kernels {
    matmul_naive: sys::openhp_matmul_naive_f32,
    matmul_tiled: sys::openhp_matmul_tiled_f32,
    matvec: [sys::openhp_matvec_scalar_f32, sys::openhp_matvec_simd_f32, sys::openhp_matvec_blocked_f32],
    matvec_rows: sys::openhp_matvec_rows_f32,
    vecmat: [sys::openhp_vecmat_scalar_f32, sys::openhp_vecmat_simd_f32, sys::openhp_vecmat_blocked_f32],
    vecmat_cols: sys::openhp_vecmat_cols_f32,
    metal: Some(sys::openhp_matmul_metal_f32),
    cuda: Some(sys::openhp_matmul_cuda_f32),
};

pub(crate) static F64: Kernels<f64> = Kernels {
    matmul_naive: sys::openhp_matmul_naive_f64,
    matmul_tiled: sys::openhp_matmul_tiled_f64,
    matvec: [sys::openhp_matvec_scalar_f64, sys::openhp_matvec_simd_f64, sys::openhp_matvec_blocked_f64],
    matvec_rows: sys::openhp_matvec_rows_f64,
    vecmat: [sys::openhp_vecmat_scalar_f64, sys::openhp_vecmat_simd_f64, sys::openhp_vecmat_blocked_f64],
    vecmat_cols: sys::openhp_vecmat_cols_f64,
    metal: None,
    cuda: None,
};

pub(crate) fn matvec<T: Float>(technique: Technique, a: &[T], x: &[T], y: &mut [T]) {
    let (m, n) = (y.len(), x.len());
    assert_eq!(a.len(), m * n, "matvec: matrix size");
    let kernel = T::kernels().matvec[technique as usize];
    unsafe { kernel(a.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m, n) };
}

pub(crate) fn vecmat<T: Float>(technique: Technique, x: &[T], a: &[T], y: &mut [T]) {
    let (m, n) = (x.len(), y.len());
    assert_eq!(a.len(), m * n, "vecmat: matrix size");
    let kernel = T::kernels().vecmat[technique as usize];
    unsafe { kernel(x.as_ptr(), a.as_ptr(), y.as_mut_ptr(), m, n) };
}

#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn matvec_rows<T: Float>(a: &[T], lda: usize, x: &[T], y: &mut [T]) {
    let (rows, n) = (y.len(), x.len());
    assert!(n <= lda, "matvec_rows: row longer than its stride");
    if rows > 0 {
        assert!(a.len() >= (rows - 1) * lda + n, "matvec_rows: matrix too short");
    }
    unsafe { (T::kernels().matvec_rows)(a.as_ptr(), lda, x.as_ptr(), y.as_mut_ptr(), 0, rows, n) };
}

#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn vecmat_cols<T: Float>(x: &[T], a: &[T], lda: usize, y: &mut [T]) {
    let (m, cols) = (x.len(), y.len());
    assert!(cols <= lda, "vecmat_cols: row longer than its stride");
    if m > 0 {
        assert!(a.len() >= (m - 1) * lda + cols, "vecmat_cols: matrix too short");
    }
    unsafe { (T::kernels().vecmat_cols)(x.as_ptr(), a.as_ptr(), y.as_mut_ptr(), m, lda, 0, cols) };
}

pub(crate) fn matmul<T: Float>(tiled: bool, a: &[T], b: &[T], c: &mut [T], m: usize, n: usize, k: usize) {
    assert!(a.len() == m * k && b.len() == k * n && c.len() == m * n, "matmul: matrix sizes");
    let kernels = T::kernels();
    let kernel = if tiled { kernels.matmul_tiled } else { kernels.matmul_naive };
    unsafe { kernel(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m, n, k) };
}

pub(crate) fn simd_backend() -> &'static str {
    let name = unsafe { CStr::from_ptr(sys::openhp_simd_backend()) };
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

    fn kernel<T: Float>(self) -> Option<GpuMatmulFn<T>> {
        match self {
            Gpu::Metal => T::kernels().metal,
            Gpu::Cuda => T::kernels().cuda,
        }
    }

    pub(crate) fn supports<T: Float>(self) -> bool {
        self.kernel::<T>().is_some() && self.available()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct InPlace {
    pub a: bool,
    pub b: bool,
    pub c: bool,
}

#[expect(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) unsafe fn matmul_gpu<T: Float>(
    gpu: Gpu, a: &[T], b: &[T], c: &mut [T], m: usize, n: usize, k: usize, in_place: InPlace,
) -> Result<()> {
    assert!(a.len() == m * k && b.len() == k * n && c.len() == m * n, "matmul: matrix sizes");
    let backend = gpu.name();
    let Some(kernel) = gpu.kernel::<T>() else {
        return Err(Error::UnsupportedType { backend, dtype: T::NAME });
    };
    let flags = (if in_place.a { sys::OPENHP_IN_PLACE_A } else { 0 })
        | (if in_place.b { sys::OPENHP_IN_PLACE_B } else { 0 })
        | (if in_place.c { sys::OPENHP_IN_PLACE_C } else { 0 });
    let mut reason: *const c_char = core::ptr::null();
    let status = unsafe { kernel(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m, n, k, flags, &mut reason) };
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