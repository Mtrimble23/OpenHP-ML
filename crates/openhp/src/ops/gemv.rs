//! Matrix-vector products (GEMV): `y = A x` and `y = x A`.

use openhp_sys as sys;

use crate::{Error, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GemvMethod {
    #[default]
    Auto,
    Scalar,
    Simd,
    RegisterBlocked,
    Multithreaded,
}

type Kernel = unsafe extern "C" fn(*const f32, *const f32, *mut f32, usize, usize);

fn matvec_kernel(method: GemvMethod) -> Kernel {
    match method {
        GemvMethod::Scalar => sys::openhp_matvec_scalar_f32,
        GemvMethod::Simd => sys::openhp_matvec_simd_f32,
        GemvMethod::Auto | GemvMethod::RegisterBlocked | GemvMethod::Multithreaded => {
            sys::openhp_matvec_blocked_f32
        }
    }
}

fn vecmat_kernel(method: GemvMethod) -> Kernel {
    match method {
        GemvMethod::Scalar => sys::openhp_vecmat_scalar_f32,
        GemvMethod::Simd => sys::openhp_vecmat_simd_f32,
        GemvMethod::Auto | GemvMethod::RegisterBlocked | GemvMethod::Multithreaded => {
            sys::openhp_vecmat_blocked_f32
        }
    }
}

pub fn matvec(a: &Tensor<f32>, x: &Tensor<f32>, method: GemvMethod) -> Result<Tensor<f32>> {
    check_ranks("matvec", a, x)?;
    let (m, n) = (a.shape()[0], a.shape()[1]);
    if x.shape()[0] != n {
        return Err(Error::ShapeMismatch { op: "matvec", reason: "vector length doesn't match the matrix's columns" });
    }

    let x = x.contiguous();
    let mut y = Tensor::zeros(&[m])?;
    let xs = x.as_slice().expect("contiguous");
    let ys = y.as_mut_slice();

    if let Some(w) = a.transposed_matrix_data() {
        debug_assert_eq!(w.len(), m * n);
        // SAFETY: w holds N*M floats, xs N, ys M; ys is new memory, so it
        // overlaps neither input.
        unsafe { vecmat_kernel(method)(xs.as_ptr(), w.as_ptr(), ys.as_mut_ptr(), n, m) };
    } else {
        let a = a.contiguous();
        let data = a.as_slice().expect("contiguous");
        debug_assert_eq!(data.len(), m * n);
        // SAFETY: data holds M*N floats, xs N, ys M; ys overlaps neither.
        unsafe { matvec_kernel(method)(data.as_ptr(), xs.as_ptr(), ys.as_mut_ptr(), m, n) };
    }
    Ok(y)
}

pub fn vecmat(x: &Tensor<f32>, a: &Tensor<f32>, method: GemvMethod) -> Result<Tensor<f32>> {
    check_ranks("vecmat", a, x)?;
    let (m, n) = (a.shape()[0], a.shape()[1]);
    if x.shape()[0] != m {
        return Err(Error::ShapeMismatch { op: "vecmat", reason: "vector length doesn't match the matrix's rows" });
    }

    let x = x.contiguous();
    let mut y = Tensor::zeros(&[n])?;
    let xs = x.as_slice().expect("contiguous");
    let ys = y.as_mut_slice();

    if let Some(w) = a.transposed_matrix_data() {
        debug_assert_eq!(w.len(), m * n);
        // SAFETY: w holds N*M floats, xs M, ys N; ys overlaps neither.
        unsafe { matvec_kernel(method)(w.as_ptr(), xs.as_ptr(), ys.as_mut_ptr(), n, m) };
    } else {
        let a = a.contiguous();
        let data = a.as_slice().expect("contiguous");
        debug_assert_eq!(data.len(), m * n);
        // SAFETY: data holds M*N floats, xs M, ys N; ys overlaps neither.
        unsafe { vecmat_kernel(method)(xs.as_ptr(), data.as_ptr(), ys.as_mut_ptr(), m, n) };
    }
    Ok(y)
}

fn check_ranks(op: &'static str, a: &Tensor<f32>, x: &Tensor<f32>) -> Result<()> {
    if a.ndim() != 2 || x.ndim() != 1 {
        return Err(Error::ShapeMismatch { op, reason: "the matrix must be 2-D and the vector 1-D" });
    }
    Ok(())
}