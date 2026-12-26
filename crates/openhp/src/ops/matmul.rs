//! Matrix-matrix product.

use openhp_sys as sys;

use super::gemv::{GemvMethod, matvec, vecmat};
use crate::{Error, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatmulBackend {
    #[default]
    Auto,
    CpuNaive,
    CpuTiled,
}

pub fn matmul(a: &Tensor<f32>, b: &Tensor<f32>, backend: MatmulBackend) -> Result<Tensor<f32>> {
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
    let (ad, bd) = (a.as_slice().expect("contiguous"), b.as_slice().expect("contiguous"));
    let cd = c.as_mut_slice();
    let kernel = match backend {
        MatmulBackend::CpuNaive => sys::openhp_matmul_naive_f32,
        MatmulBackend::Auto | MatmulBackend::CpuTiled => sys::openhp_matmul_tiled_f32,
    };
    unsafe { kernel(ad.as_ptr(), bd.as_ptr(), cd.as_mut_ptr(), m, n, k) };
    Ok(c)
}