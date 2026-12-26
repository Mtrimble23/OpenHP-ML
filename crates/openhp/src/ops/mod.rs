mod gemv;
#[cfg(feature = "std")]
mod gemv_parallel;
mod matmul;

pub use gemv::{GemvMethod, matvec, vecmat};
pub use matmul::{MatmulBackend, matmul};