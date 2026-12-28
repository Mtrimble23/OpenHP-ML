//! Reductions: sum, max and min over one axis or the whole tensor.

use crate::kernels;
use crate::tensor::MAX_DIMS;
use crate::{Error, Float, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

const EMPTY: Error =
    Error::ShapeMismatch { op: "reduce", reason: "max and min need at least one element" };

pub fn reduce<T: Float>(op: ReduceOp, x: &Tensor<T>, axis: usize, keep_dim: bool) -> Result<Tensor<T>> {
    let ndim = x.ndim();
    if axis >= ndim {
        return Err(Error::DimOutOfRange { dim: axis, ndim });
    }
    let shape = x.shape();
    let outer: usize = shape[..axis].iter().product();
    let n = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    if n == 0 && op != ReduceOp::Sum && outer * inner > 0 {
        return Err(EMPTY);
    }

    let mut dims = [0; MAX_DIMS];
    dims[..ndim].copy_from_slice(shape);
    let out_shape = if keep_dim {
        dims[axis] = 1;
        &dims[..ndim]
    } else {
        dims.copy_within(axis + 1..ndim, axis);
        &dims[..ndim - 1]
    };
    let mut out = Tensor::zeros(out_shape)?;
    let x = x.contiguous();
    kernels::reduce(op, x.as_slice().expect("contiguous"), outer, n, inner, out.as_mut_slice());
    Ok(out)
}

pub fn reduce_all<T: Float>(op: ReduceOp, x: &Tensor<T>) -> Result<Tensor<T>> {
    if x.is_empty() && op != ReduceOp::Sum {
        return Err(EMPTY);
    }
    let mut out = Tensor::zeros(&[])?;
    let x = x.contiguous();
    kernels::reduce(op, x.as_slice().expect("contiguous"), 1, x.len(), 1, out.as_mut_slice());
    Ok(out)
}