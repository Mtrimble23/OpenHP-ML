//! The element types a tensor can hold.

/// A type a [`Tensor`](crate::Tensor) can store.
///
/// # Safety
///
/// Tensors allocate zero-filled memory and copy elements as raw bytes, so an
/// implementing type must be plain data: `Copy`, and valid when every byte is
/// zero. Every primitive number type is; a type holding a reference or a
/// `NonZero` value is not. That's why the trait is `unsafe` to implement.
pub unsafe trait Element: Copy + Default + PartialEq + core::fmt::Debug + Send + Sync + 'static {}

macro_rules! impl_element {
    ($($t:ty),*) => { $(
        unsafe impl Element for $t {}
    )* };
}

impl_element!(f32, f64, i8, i16, i32, i64, u8, u16, u32, u64, isize, usize);