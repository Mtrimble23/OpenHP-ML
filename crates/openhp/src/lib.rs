#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

mod element;
mod error;
mod float;
mod kernels;
mod storage;
mod tensor;

pub mod ops;
#[cfg(feature = "std")]
pub mod runtime;

pub use element::Element;
pub use error::{Error, Result};
pub use float::Float;
pub use tensor::{MAX_DIMS, Tensor};

pub fn simd_backend() -> &'static str {
    kernels::simd_backend()
}