//! Errors. Every fallible function returns `Result<T, Error>`: no panics for
//! bad input and no exceptions, so it works the same on a microcontroller.

use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    TooManyDims { ndim: usize, max: usize },
    SizeOverflow,
    OutOfMemory { bytes: usize },
    LengthMismatch { expected: usize, actual: usize },
    DimOutOfRange { dim: usize, ndim: usize },
    NotContiguous { op: &'static str },
    ShapeMismatch { op: &'static str, reason: &'static str },
    BackendUnavailable { backend: &'static str },
    Backend { backend: &'static str, reason: &'static str },
    UnsupportedType { backend: &'static str, dtype: &'static str },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::TooManyDims { ndim, max } => {
                write!(f, "shape has {ndim} dimensions, more than the maximum of {max}")
            }
            Error::SizeOverflow => write!(f, "tensor size overflows usize"),
            Error::OutOfMemory { bytes } => write!(f, "out of memory allocating {bytes} bytes"),
            Error::LengthMismatch { expected, actual } => {
                write!(f, "shape needs {expected} elements but the data has {actual}")
            }
            Error::DimOutOfRange { dim, ndim } => {
                write!(f, "dimension {dim} is out of range for a {ndim}-D tensor")
            }
            Error::NotContiguous { op } => {
                write!(f, "{op}: tensor is not contiguous; call contiguous() first")
            }
            Error::ShapeMismatch { op, reason } => write!(f, "{op}: {reason}"),
            Error::BackendUnavailable { backend } => {
                write!(f, "the {backend} is not built in or has no GPU here")
            }
            Error::Backend { backend, reason } => write!(f, "{backend}: {reason}"),
            Error::UnsupportedType { backend, dtype } => {
                write!(f, "the {backend} backend has no {dtype} kernel")
            }
        }
    }
}

// core::error::Error works without std, so `?` converts these into
// Box<dyn std::error::Error> and friends on desktop too.
impl core::error::Error for Error {}

/// `Result` with this crate's [`Error`] as the default error type.
pub type Result<T, E = Error> = core::result::Result<T, E>;