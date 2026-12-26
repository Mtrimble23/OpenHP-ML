//! The memory under a tensor: owned and aligned, or borrowed for the whole
//! program (`'static`).

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use core::ptr::NonNull;

use crate::{Element, Error, Result};

/// Alignment of owned buffers: a 64-byte cache line, and enough for any SIMD load.
pub(crate) const ALIGN: usize = 64;

/// A zero-filled, `ALIGN`-aligned heap buffer of `len` elements.
///
/// `Vec<T>` would only align to `align_of::<T>()` (4 bytes for f32), so this
/// manages the allocation by hand: the one place in the crate that does.
pub(crate) struct AlignedBuf<T: Element> {
    ptr: NonNull<T>,
    len: usize,
}

impl<T: Element> AlignedBuf<T> {
    pub(crate) fn zeroed(len: usize) -> Result<Self> {
        let layout = Self::layout(len)?;
        // SAFETY: the layout has a non-zero size (layout() never returns 0).
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw.cast::<T>()).ok_or(Error::OutOfMemory { bytes: layout.size() })?;
        Ok(Self { ptr, len })
    }

    fn layout(len: usize) -> Result<Layout> {
        let bytes = len.checked_mul(size_of::<T>()).ok_or(Error::SizeOverflow)?;
        // Allocating 0 bytes is not allowed, so always ask for at least ALIGN.
        Layout::from_size_align(bytes.max(ALIGN), ALIGN).map_err(|_| Error::SizeOverflow)
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: ptr points to `len` initialized elements (zero-filled, and
        // zero is a valid T by the Element contract) that live as long as self.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as above, and &mut self guarantees no other access.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Element> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        let layout = Self::layout(self.len).expect("layout was valid at allocation");
        unsafe { dealloc(self.ptr.as_ptr().cast(), layout) };
    }
}

// SAFETY: AlignedBuf uniquely owns its memory, like Vec<T>. Moving it to
// another thread or sharing &AlignedBuf is safe whenever it is for T itself.
unsafe impl<T: Element> Send for AlignedBuf<T> {}
unsafe impl<T: Element> Sync for AlignedBuf<T> {}

pub(crate) enum Storage<T: Element> {
    Owned(AlignedBuf<T>),
    Static(&'static [T]),
}

impl<T: Element> Storage<T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Storage::Owned(buf) => buf.as_slice(),
            Storage::Static(data) => data,
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        match self {
            Storage::Owned(buf) => Some(buf.as_mut_slice()),
            Storage::Static(_) => None,
        }
    }

    pub(crate) fn is_owned(&self) -> bool {
        matches!(self, Storage::Owned(_))
    }
}