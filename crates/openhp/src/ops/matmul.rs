//! Matrix-matrix product.

use super::gemv::{GemvMethod, matvec, vecmat};
use crate::kernels::{self, Gpu, InPlace, Strided};
use crate::{Error, Float, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatmulBackend {
    #[default]
    Auto,
    CpuNaive,
    CpuTiled,
    CpuPacked,
    Metal,
    Cuda,
}

impl MatmulBackend {
    pub fn available(self) -> bool {
        match self {
            MatmulBackend::Metal => Gpu::Metal.available(),
            MatmulBackend::Cuda => Gpu::Cuda.available(),
            MatmulBackend::Auto 
            | MatmulBackend::CpuNaive 
            | MatmulBackend::CpuTiled 
            | MatmulBackend::CpuPacked => true,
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
        MatmulBackend::CpuPacked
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

    let mut c = Tensor::zeros(&[m, n])?;
    let backend = resolve::<T>(backend, m, n, k);
    if matches!(backend, MatmulBackend::Auto | MatmulBackend::CpuPacked) {
        let (sa, sb) = (a.strides(), b.strides());
        let a = Strided { data: a.data(), rs: sa[0], cs: sa[1] };
        let b = Strided { data: b.data(), rs: sb[0], cs: sb[1] };
        kernels::gemm(a, b, c.as_mut_slice(), n, m, n, k, false)?;
        return Ok(c);
    }

    let (a, b) = (a.contiguous(), b.contiguous());
    let in_place = InPlace { a: a.is_paged(), b: b.is_paged(), c: c.is_paged() };
    let (ad, bd) = (a.as_slice().expect("contiguous"), b.as_slice().expect("contiguous"));
    let cd = c.as_mut_slice();
    match backend {
        MatmulBackend::CpuNaive => kernels::matmul(false, ad, bd, cd, m, n, k),
        MatmulBackend::CpuTiled => kernels::matmul(true, ad, bd, cd, m, n, k),
        MatmulBackend::Metal | MatmulBackend::Cuda => {
            let gpu = if backend == MatmulBackend::Metal { Gpu::Metal } else { Gpu::Cuda };
            unsafe { kernels::matmul_gpu(gpu, ad, bd, cd, m, n, k, in_place)? }
        }
        MatmulBackend::Auto | MatmulBackend::CpuPacked => unreachable!("andled above"),
    }
    Ok(c)
}