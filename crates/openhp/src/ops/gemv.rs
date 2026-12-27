//! Matrix-vector products (GEMV): `y = A x` and `y = x A`.

use crate::kernels::{self, Technique};
use crate::{Error, Float, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GemvMethod {
    #[default]
    Auto,
    Scalar,
    Simd,
    RegisterBlocked,
    Multithreaded,
}

const THREAD_MIN_WORK: usize = 1 << 18;

impl GemvMethod {
    fn resolve(self, work: usize) -> Self {
        match self {
            GemvMethod::Auto if cfg!(feature = "std") && work >= THREAD_MIN_WORK => {
                GemvMethod::Multithreaded
            }
            GemvMethod::Auto => GemvMethod::RegisterBlocked,
            method => method,
        }
    }
}

fn run_matvec<T: Float>(method: GemvMethod, a: &[T], x: &[T], y: &mut [T]) {
    match method.resolve(a.len()) {
        GemvMethod::Scalar => kernels::matvec(Technique::Scalar, a, x, y),
        GemvMethod::Simd => kernels::matvec(Technique::Simd, a, x, y),
        #[cfg(feature = "std")]
        GemvMethod::Multithreaded => {
            super::gemv_parallel::matvec(crate::runtime::ThreadPool::global(), a, x, y)
        }
        _ => kernels::matvec(Technique::Blocked, a, x, y),
    }
}

fn run_vecmat<T: Float>(method: GemvMethod, x: &[T], a: &[T], y: &mut [T]) {
    match method.resolve(a.len()) {
        GemvMethod::Scalar => kernels::vecmat(Technique::Scalar, x, a, y),
        GemvMethod::Simd => kernels::vecmat(Technique::Simd, x, a, y),
        #[cfg(feature = "std")]
        GemvMethod::Multithreaded => {
            super::gemv_parallel::vecmat(crate::runtime::ThreadPool::global(), x, a, y)
        }
        _ => kernels::vecmat(Technique::Blocked, x, a, y),
    }
}

pub fn matvec<T: Float>(a: &Tensor<T>, x: &Tensor<T>, method: GemvMethod) -> Result<Tensor<T>> {
    check_ranks("matvec", a, x)?;
    let (m, n) = (a.shape()[0], a.shape()[1]);
    if x.shape()[0] != n {
        return Err(Error::ShapeMismatch { op: "matvec", reason: "vector length doesn't match the matrix's columns" });
    }

    let x = x.contiguous();
    let xs = x.as_slice().expect("contiguous");
    let mut y = Tensor::zeros(&[m])?;
    let ys = y.as_mut_slice();

    if let Some(w) = a.transposed_matrix_data() {
        run_vecmat(method, xs, w, ys);
    } else {
        let a = a.contiguous();
        run_matvec(method, a.as_slice().expect("contiguous"), xs, ys);
    }
    Ok(y)
}

pub fn vecmat<T: Float>(x: &Tensor<T>, a: &Tensor<T>, method: GemvMethod) -> Result<Tensor<T>> {
    check_ranks("vecmat", a, x)?;
    let (m, n) = (a.shape()[0], a.shape()[1]);
    if x.shape()[0] != m {
        return Err(Error::ShapeMismatch { op: "vecmat", reason: "vector length doesn't match the matrix's rows" });
    }

    let x = x.contiguous();
    let xs = x.as_slice().expect("contiguous");
    let mut y = Tensor::zeros(&[n])?;
    let ys = y.as_mut_slice();

    if let Some(w) = a.transposed_matrix_data() {
        run_matvec(method, w, xs, ys); 
    } else {
        let a = a.contiguous();
        run_vecmat(method, xs, a.as_slice().expect("contiguous"), ys);
    }
    Ok(y)
}

fn check_ranks<T: Float>(op: &'static str, a: &Tensor<T>, x: &Tensor<T>) -> Result<()> {
    if a.ndim() != 2 || x.ndim() != 1 {
        return Err(Error::ShapeMismatch { op, reason: "the matrix must be 2-D and the vector 1-D" });
    }
    Ok(())
}