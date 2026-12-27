//! Matrix-matrix product.

use super::gemv::{GemvMethod, matvec, vecmat};
use crate::kernels::{self, Gpu, InPlace};
use crate::{Error, Float, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatmulBackend {
    #[default]
    Auto,
    CpuNaive,
    CpuTiled,
    Metal,
    Cuda,
}

impl MatmulBackend {
    pub fn available(self) -> bool {
        match self {
            MatmulBackend::Metal => Gpu::Metal.available(),
            MatmulBackend::Cuda => Gpu::Cuda.available(),
            MatmulBackend::Auto | MatmulBackend::CpuNaive | MatmulBackend::CpuTiled => true,
        }
    }
}
const GPU_MIN_WORK: usize = 1 << 24;

fn resolve<T: Float>(backend: MatmulBackend, m: usize, n: usize, k: usize) -> MatmulBackend {
    if backend != MatmulBackend::Auto {
        return backend;
    }
    let large = k != 0 && m.saturating_mul(n) >= GPU_MIN_WORK / k;
    if large && Gpu::Metal.supports::<T>() {
        MatmulBackend::Metal
    } else if large && Gpu::Cuda.supports::<T>() {
        MatmulBackend::Cuda
    } else {
        MatmulBackend::CpuTiled
    }
}

pub fn matmul<T: Float>(a: &Tensor<T>, b: &Tensor<T>, backend: MatmulBackend) -> Result<Tensor<T>> {
    if a.ndim() != 2 || b.ndim() != 2 {
        return Err(Error::ShapeMismatch { op: "matmul", reason: "both inputs must be 2-D" });
    }
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    if b.shape()[0] != k {
        return Err(Error::ShapeMismatch {
            op: "matmul",
            reason: "inner dimensions differ (a is M x K, b must be K x N)",
        });
    }

    if backend == MatmulBackend::Auto && (n == 1 || m == 1) {
        return if n == 1 {
            matvec(a, &b.contiguous().reshape(&[k])?, GemvMethod::Auto)?.reshape(&[m, 1])
        } else {
            vecmat(&a.contiguous().reshape(&[k])?, b, GemvMethod::Auto)?.reshape(&[1, n])
        };
    }

    let (a, b) = (a.contiguous(), b.contiguous());
    let mut c = Tensor::zeros(&[m, n])?;
    let in_place = InPlace { a: a.is_paged(), b: b.is_paged(), c: c.is_paged() };
    let (ad, bd) = (a.as_slice().expect("contiguous"), b.as_slice().expect("contiguous"));
    let cd = c.as_mut_slice();
    match resolve::<T>(backend, m, n, k) {
        MatmulBackend::CpuNaive => kernels::matmul(false, ad, bd, cd, m, n, k),
        MatmulBackend::Auto | MatmulBackend::CpuTiled => kernels::matmul(true, ad, bd, cd, m, n, k),
        gpu @ (MatmulBackend::Metal | MatmulBackend::Cuda) => {
            let gpu = if gpu == MatmulBackend::Metal { Gpu::Metal } else { Gpu::Cuda };
            unsafe { kernels::matmul_gpu(gpu, ad, bd, cd, m, n, k, in_place)? }
        }
    }
    Ok(c)
}