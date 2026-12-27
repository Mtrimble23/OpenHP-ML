//! Floating-point element types: `f32` and `f64`

use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use crate::Element;
use crate::kernels::Kernels;

pub trait Float:
    Element
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + sealed::Sealed
{
    const ZERO: Self;
    const ONE: Self;
    const NAME: &'static str;

    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
}

pub(crate) mod sealed {
    pub trait Sealed: Sized + 'static {
        fn kernels() -> &'static crate::kernels::Kernels<Self>;
    }
}

impl sealed::Sealed for f32 {
    fn kernels() -> &'static Kernels<f32> {
        &crate::kernels::F32
    }
}

impl sealed::Sealed for f64 {
    fn kernels() -> &'static Kernels<f64> {
        &crate::kernels::F64
    }
}

impl Float for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const NAME: &'static str = "f32";

    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Float for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const NAME: &'static str = "f64";

    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
}