//! Element-wise ops: binary ops with broadcasting, and unary ops.

use crate::kernels;
use crate::tensor::MAX_DIMS;
use crate::{Error, Float, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnaryOp {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Sigmoid,
    Relu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dim {
    size: usize,
    sa: usize,
    sb: usize,
}

const UNIT: Dim = Dim { size: 1, sa: 0, sb: 0 };

pub fn binary<T: Float>(op: BinaryOp, a: &Tensor<T>, b: &Tensor<T>) -> Result<Tensor<T>> {
    let ndim = a.ndim().max(b.ndim());
    let mut shape = [0; MAX_DIMS];
    let mut dims = [UNIT; MAX_DIMS];
    for d in 0..ndim {
        let (na, sa) = aligned(a, ndim, d);
        let (nb, sb) = aligned(b, ndim, d);
        let size = if na == nb || nb == 1 {
            na
        } else if na == 1 {
            nb
        } else {
            return Err(Error::ShapeMismatch { op: "binary op", reason: "shapes can't be broadcast together" });
        };
        shape[d] = size;
        dims[d] = Dim { size, sa: if na == 1 { 0 } else { sa }, sb: if nb == 1 { 0 } else { sb } };
    }

    let mut out = Tensor::zeros(&shape[..ndim])?;
    if out.is_empty() {
        return Ok(out);
    }

    let (dims, n) = merge(&dims[..ndim]);
    let (run, outer) = dims[..n].split_last().expect("merge returns at least one dimension");
    let (a_data, b_data) = (a.data(), b.data());
    let mut index = [0; MAX_DIMS];
    let (mut off_a, mut off_b) = (0, 0);
    for chunk in out.as_mut_slice().chunks_exact_mut(run.size) {
        kernels::binary(op, &a_data[off_a..], run.sa, &b_data[off_b..], run.sb, chunk);
        for d in (0..outer.len()).rev() {
            index[d] += 1;
            off_a += outer[d].sa;
            off_b += outer[d].sb;
            if index[d] < outer[d].size {
                break;
            }
            off_a -= outer[d].size * outer[d].sa;
            off_b -= outer[d].size * outer[d].sb;
            index[d] = 0;
        }
    }
    Ok(out)
}

fn aligned<T: Float>(t: &Tensor<T>, ndim: usize, d: usize) -> (usize, usize) {
    let lead = ndim - t.ndim();
    if d < lead { (1, 0) } else { (t.shape()[d - lead], t.strides()[d - lead]) }
}

fn merge(dims: &[Dim]) -> ([Dim; MAX_DIMS], usize) {
    let mut out = [UNIT; MAX_DIMS];
    let mut n = 0;
    for &d in dims.iter().filter(|d| d.size != 1) {
        match out[..n].last_mut() {
            Some(o) if o.sa == d.sa * d.size && o.sb == d.sb * d.size => {
                *o = Dim { size: o.size * d.size, ..d };
            }
            _ => {
                out[n] = d;
                n += 1;
            }
        }
    }
    (out, n.max(1))
}

pub fn unary<T: Float>(op: UnaryOp, x: &Tensor<T>) -> Result<Tensor<T>> {
    let x = x.contiguous();
    let mut out = Tensor::zeros(x.shape())?;
    kernels::unary(op, x.as_slice().expect("contiguous"), out.as_mut_slice());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dim(size: usize, sa: usize, sb: usize) -> Dim {
        Dim { size, sa, sb }
    }

    #[test]
    fn merge_joins_contiguous_dims() {
        let (d, n) = merge(&[dim(4, 15, 15), dim(5, 3, 3), dim(3, 1, 1)]);
        assert_eq!(&d[..n], &[dim(60, 1, 1)]);
    }

    #[test]
    fn merge_keeps_a_broadcast_boundary() {
        // [4, 3] + [3]: b repeats every row, so the rows can't join.
        let (d, n) = merge(&[dim(4, 3, 0), dim(3, 1, 1)]);
        assert_eq!(&d[..n], &[dim(4, 3, 0), dim(3, 1, 1)]);
        // [4, 3] + [4, 1]: b is constant along each row.
        let (d, n) = merge(&[dim(4, 3, 1), dim(3, 1, 0)]);
        assert_eq!(&d[..n], &[dim(4, 3, 1), dim(3, 1, 0)]);
    }

    #[test]
    fn merge_drops_size_one_dims() {
        let (d, n) = merge(&[dim(1, 0, 0), dim(4, 1, 1), dim(1, 0, 0)]);
        assert_eq!(&d[..n], &[dim(4, 1, 1)]);
        let (d, n) = merge(&[dim(1, 0, 0)]);
        assert_eq!(&d[..n], &[UNIT]);
        let (d, n) = merge(&[]);
        assert_eq!(&d[..n], &[UNIT]);
    }
}