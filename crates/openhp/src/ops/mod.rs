mod gemv;
mod matmul;

pub use gemv::{GemvMethod, matvec, vecmat};
pub use matmul::{MatmulBackend, matmul};