mod elementwise;
mod gemv;
#[cfg(feature = "std")]
mod gemv_parallel;
mod matmul;
mod reduce;

pub use elementwise::{BinaryOp, UnaryOp, binary, unary};
pub use gemv::{GemvMethod, matvec, vecmat};
pub use matmul::{MatmulBackend, matmul};
pub use reduce::{ReduceOp, reduce, reduce_all};