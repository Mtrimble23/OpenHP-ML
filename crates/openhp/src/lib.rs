#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

mod element;
mod error;
mod storage;
mod tensor;

pub mod ops;

pub use element::Element;
pub use error::{Error, Result};
pub use tensor::{MAX_DIMS, Tensor};

pub fn simd_backend() -> &'static str {
    let name = unsafe { core::ffi::CStr::from_ptr(openhp_sys::openhp_simd_backend()) };
    name.to_str().unwrap_or("unknown")
}