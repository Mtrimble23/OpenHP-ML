//! The n-dimensional tensor.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::ops::{Index, IndexMut};

use crate::storage::{AlignedBuf, Storage};
use crate::ops::{self, BinaryOp, ReduceOp, UnaryOp};
use crate::{Element, Error, Float, Result};

pub const MAX_DIMS: usize = 8;

pub struct Tensor<T: Element> {
    storage: Arc<Storage<T>>,
    shape: [usize; MAX_DIMS],
    strides: [usize; MAX_DIMS],
    ndim: usize,
    len: usize,
    offset: usize, 
}

impl<T: Element> Clone for Tensor<T> {
    fn clone(&self) -> Self {
        Self { storage: Arc::clone(&self.storage), ..*self }
    }
}

impl<T: Element> Tensor<T> {
    // ---- Creation ---------------------------------------------------------------

    pub fn zeros(shape: &[usize]) -> Result<Self> {
        let (dims, len) = checked_shape(shape)?;
        let storage = Storage::Owned(AlignedBuf::zeroed(len)?);
        Ok(Self::contiguous_over(Arc::new(storage), dims, shape.len(), len))
    }

    pub fn full(shape: &[usize], value: T) -> Result<Self> {
        let mut t = Self::zeros(shape)?;
        t.as_mut_slice().fill(value);
        Ok(t)
    }

    pub fn from_slice(data: &[T], shape: &[usize]) -> Result<Self> {
        let mut t = Self::zeros(shape)?;
        if data.len() != t.len {
            return Err(Error::LengthMismatch { expected: t.len, actual: data.len() });
        }
        t.as_mut_slice().copy_from_slice(data);
        Ok(t)
    }

    pub fn from_static(data: &'static [T], shape: &[usize]) -> Result<Self> {
        let (dims, len) = checked_shape(shape)?;
        if data.len() != len {
            return Err(Error::LengthMismatch { expected: len, actual: data.len() });
        }
        Ok(Self::contiguous_over(Arc::new(Storage::Static(data)), dims, shape.len(), len))
    }

    pub fn scalar(value: T) -> Self {
        Self::full(&[], value).expect("one element always fits")
    }

    fn contiguous_over(storage: Arc<Storage<T>>, shape: [usize; MAX_DIMS], ndim: usize, len: usize) -> Self {
        Self { storage, shape, strides: contiguous_strides(&shape[..ndim]), ndim, len, offset: 0 }
    }

    // ---- Metadata ---------------------------------------------------------------

    pub fn shape(&self) -> &[usize] {
        &self.shape[..self.ndim]
    }
    pub fn strides(&self) -> &[usize] {
        &self.strides[..self.ndim]
    }
    pub fn ndim(&self) -> usize {
        self.ndim
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_contiguous(&self) -> bool {
        let mut expected = 1;
        for d in (0..self.ndim).rev() {
            if self.shape[d] != 1 && self.strides[d] != expected {
                return false;
            }
            expected *= self.shape[d];
        }
        true
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    pub fn is_static(&self) -> bool {
        !self.storage.is_owned()
    }

    pub(crate) fn is_paged(&self) -> bool {
        self.offset == 0 && self.is_contiguous() && self.storage.is_paged()
    }

    // ---- Reading ----------------------------------------------------------------

    pub fn as_slice(&self) -> Option<&[T]> {
        self.is_contiguous()
            .then(|| &self.storage.as_slice()[self.offset..self.offset + self.len])
    }

    pub fn get(&self, index: &[usize]) -> Option<T> {
        self.offset_of(index).map(|off| self.storage.as_slice()[off])
    }

    pub fn item(&self) -> Result<T> {
        if self.len != 1 {
            return Err(Error::LengthMismatch { expected: 1, actual: self.len });
        }
        Ok(self.storage.as_slice()[self.offset])
    }

    pub fn to_vec(&self) -> Vec<T> {
        match self.as_slice() {
            Some(data) => data.to_vec(),
            None => {
                let data = self.storage.as_slice();
                let mut out = Vec::with_capacity(self.len);
                self.for_each_offset(|off| out.push(data[off]));
                out
            }
        }
    }

    // ---- Writing ----------------------------------------------------------------

    /// The elements as one writable slice, in row-major order.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if !self.is_contiguous() || !self.is_sole_owner() {
            *self = self.deep_clone();
        }
        let (offset, len) = (self.offset, self.len);
        let storage = Arc::get_mut(&mut self.storage).expect("sole owner, checked above");
        let data = storage.as_mut_slice().expect("owned, checked above");
        &mut data[offset..offset + len]
    }

    pub fn set(&mut self, index: &[usize], value: T) {
        self[index] = value;
    }

    fn is_sole_owner(&mut self) -> bool {
        Arc::get_mut(&mut self.storage).is_some_and(|s| s.is_owned())
    }

    // ---- Views (no copy) ----------------------------------------------------------

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        for dim in [dim0, dim1] {
            if dim >= self.ndim {
                return Err(Error::DimOutOfRange { dim, ndim: self.ndim });
            }
        }
        let mut t = self.clone();
        t.shape.swap(dim0, dim1);
        t.strides.swap(dim0, dim1);
        Ok(t)
    }

    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        let (dims, len) = checked_shape(shape)?;
        if len != self.len {
            return Err(Error::LengthMismatch { expected: self.len, actual: len });
        }
        if !self.is_contiguous() {
            return Err(Error::NotContiguous { op: "reshape" });
        }
        Ok(Self { strides: contiguous_strides(&dims[..shape.len()]), shape: dims, ndim: shape.len(), ..self.clone() })
    }

    // ---- Copies -----------------------------------------------------------------

    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() { self.clone() } else { self.deep_clone() }
    }

    pub fn deep_clone(&self) -> Self {
        let mut out = Self::zeros(self.shape()).expect("this shape was already valid");
        let src = self.storage.as_slice();
        let dst = Arc::get_mut(&mut out.storage).and_then(|s| s.as_mut_slice()).expect("new, owned");
        match self.as_slice() {
            Some(data) => dst.copy_from_slice(data),
            None => {
                let mut n = 0;
                self.for_each_offset(|off| {
                    dst[n] = src[off];
                    n += 1;
                });
            }
        }
        out
    }

    // ---- For the ops ------------------------------------------------------------

    pub(crate) fn data(&self) -> &[T] {
        &self.storage.as_slice()[self.offset..]
    }

    pub(crate) fn transposed_matrix_data(&self) -> Option<&[T]> {
        let is_transposed = self.ndim == 2
            && !self.is_contiguous()
            && self.strides[0] == 1
            && self.strides[1] == self.shape[0];
        is_transposed.then(|| &self.storage.as_slice()[self.offset..self.offset + self.len])
    }

    // ---- Internals --------------------------------------------------------------

    fn offset_of(&self, index: &[usize]) -> Option<usize> {
        if index.len() != self.ndim {
            return None;
        }
        let mut off = self.offset;
        for ((&i, &size), &stride) in index.iter().zip(self.shape()).zip(self.strides()) {
            if i >= size {
                return None;
            }
            off += i * stride;
        }
        Some(off)
    }

    fn for_each_offset(&self, mut f: impl FnMut(usize)) {
        let mut index = [0usize; MAX_DIMS];
        let mut off = self.offset;
        for _ in 0..self.len {
            f(off);
            for d in (0..self.ndim).rev() {
                index[d] += 1;
                if index[d] < self.shape[d] {
                    off += self.strides[d];
                    break;
                }
                off -= (self.shape[d] - 1) * self.strides[d];
                index[d] = 0;
            }
        }
    }
}

impl<T: Float> Tensor<T> {
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        ops::matmul(self, other, ops::MatmulBackend::Auto)
    }

    // ---- Element-wise, with broadcasting ------------------------------------------

    pub fn add(&self, other: &Self) -> Result<Self> {
        ops::binary(BinaryOp::Add, self, other)
    }
    pub fn sub(&self, other: &Self) -> Result<Self> {
        ops::binary(BinaryOp::Sub, self, other)
    }
    pub fn mul(&self, other: &Self) -> Result<Self> {
        ops::binary(BinaryOp::Mul, self, other)
    }
    pub fn div(&self, other: &Self) -> Result<Self> {
        ops::binary(BinaryOp::Div, self, other)
    }
    pub fn maximum(&self, other: &Self) -> Result<Self> {
        ops::binary(BinaryOp::Max, self, other)
    }
    pub fn minimum(&self, other: &Self) -> Result<Self> {
        ops::binary(BinaryOp::Min, self, other)
    }
    pub fn add_scalar(&self, value: T) -> Result<Self> {
        ops::binary(BinaryOp::Add, self, &Self::scalar(value))
    }
    pub fn mul_scalar(&self, value: T) -> Result<Self> {
        ops::binary(BinaryOp::Mul, self, &Self::scalar(value))
    }

    pub fn neg(&self) -> Result<Self> {
        ops::unary(UnaryOp::Neg, self)
    }
    pub fn abs(&self) -> Result<Self> {
        ops::unary(UnaryOp::Abs, self)
    }
    pub fn exp(&self) -> Result<Self> {
        ops::unary(UnaryOp::Exp, self)
    }
    pub fn log(&self) -> Result<Self> {
        ops::unary(UnaryOp::Log, self)
    }
    pub fn sqrt(&self) -> Result<Self> {
        ops::unary(UnaryOp::Sqrt, self)
    }
    pub fn tanh(&self) -> Result<Self> {
        ops::unary(UnaryOp::Tanh, self)
    }
    pub fn sigmoid(&self) -> Result<Self> {
        ops::unary(UnaryOp::Sigmoid, self)
    }
    pub fn relu(&self) -> Result<Self> {
        ops::unary(UnaryOp::Relu, self)
    }

    // ---- Reductions ---------------------------------------------------------------
    // The whole-tensor ones return a 0-d tensor: `t.sum()?.item()?` for the number.

    pub fn sum(&self) -> Result<Self> {
        ops::reduce_all(ReduceOp::Sum, self)
    }
    pub fn max(&self) -> Result<Self> {
        ops::reduce_all(ReduceOp::Max, self)
    }
    pub fn min(&self) -> Result<Self> {
        ops::reduce_all(ReduceOp::Min, self)
    }
    pub fn mean(&self) -> Result<Self> {
        self.sum()?.div(&Self::scalar(T::from_f64(self.len as f64)))
    }
    pub fn sum_axis(&self, axis: usize, keep_dim: bool) -> Result<Self> {
        ops::reduce(ReduceOp::Sum, self, axis, keep_dim)
    }
    pub fn max_axis(&self, axis: usize, keep_dim: bool) -> Result<Self> {
        ops::reduce(ReduceOp::Max, self, axis, keep_dim)
    }
    pub fn min_axis(&self, axis: usize, keep_dim: bool) -> Result<Self> {
        ops::reduce(ReduceOp::Min, self, axis, keep_dim)
    }
    pub fn mean_axis(&self, axis: usize, keep_dim: bool) -> Result<Self> {
        let n = self.shape().get(axis).copied().unwrap_or(1);
        self.sum_axis(axis, keep_dim)?.div(&Self::scalar(T::from_f64(n as f64)))
    }
}

impl<T: Element> Index<&[usize]> for Tensor<T> {
    type Output = T;
    fn index(&self, index: &[usize]) -> &T {
        let off = self.offset_of(index).unwrap_or_else(|| {
            panic!("index {index:?} is out of range for a tensor of shape {:?}", self.shape())
        });
        &self.storage.as_slice()[off]
    }
}

impl<T: Element> IndexMut<&[usize]> for Tensor<T> {
    fn index_mut(&mut self, index: &[usize]) -> &mut T {
        let Some(mut off) = self.offset_of(index) else {
            panic!("index {index:?} is out of range for a tensor of shape {:?}", self.shape())
        };
        if !self.is_sole_owner() {
            *self = self.deep_clone();
            off = self.offset_of(index).expect("same shape");
        }
        let storage = Arc::get_mut(&mut self.storage).expect("sole owner, checked above");
        &mut storage.as_mut_slice().expect("owned, checked above")[off]
    }
}

impl<T: Element, const N: usize> Index<[usize; N]> for Tensor<T> {
    type Output = T;
    fn index(&self, index: [usize; N]) -> &T {
        &self[&index[..]]
    }
}
impl<T: Element, const N: usize> IndexMut<[usize; N]> for Tensor<T> {
    fn index_mut(&mut self, index: [usize; N]) -> &mut T {
        &mut self[&index[..]]
    }
}

impl<T: Element> fmt::Debug for Tensor<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.to_vec();
        write!(f, "Tensor {{ shape: {:?}, data: {:?}", self.shape(), &data[..data.len().min(8)])?;
        if data.len() > 8 {
            write!(f, " (and {} more)", data.len() - 8)?;
        }
        write!(f, " }}")
    }
}

fn checked_shape(shape: &[usize]) -> Result<([usize; MAX_DIMS], usize)> {
    if shape.len() > MAX_DIMS {
        return Err(Error::TooManyDims { ndim: shape.len(), max: MAX_DIMS });
    }
    let mut dims = [0; MAX_DIMS];
    dims[..shape.len()].copy_from_slice(shape);
    let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or(Error::SizeOverflow)?;
    Ok((dims, len))
}

fn contiguous_strides(shape: &[usize]) -> [usize; MAX_DIMS] {
    let mut strides = [0; MAX_DIMS];
    let mut stride = 1;
    for d in (0..shape.len()).rev() {
        strides[d] = stride;
        stride *= shape[d];
    }
    strides
}