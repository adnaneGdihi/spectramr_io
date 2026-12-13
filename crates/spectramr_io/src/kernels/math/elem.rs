//! The plane's float element, real or complex: the one trait beside [`Real`] that the kernels over
//! `f32`, `f64`, `Complex<f32>` and `Complex<f64>` bound on, each method as torch computes it.

use super::Real;
use super::elementwise::{add_alpha, mul_real};
use num_complex::Complex;

pub trait Elem: Copy + Send + Sync + 'static {
    /// The float of its real and imaginary parts.
    type R: Real;
    /// `|x|`: a real's absolute value, a complex's hypot (torch's `abs`).
    fn magnitude(self) -> Self::R;
    /// [`magnitude`](Elem::magnitude) of every element of `src` into `out` (common length).
    fn magnitudes(src: &[Self], out: &mut [Self::R]) {
        for (o, &v) in out.iter_mut().zip(src) {
            *o = v.magnitude();
        }
    }
    /// `self / d` for the real `d` of a coil root.
    fn over(self, d: Self::R) -> Self;
    /// `self * f` as torch multiplies by a float32 factor: a real in its own dtype, a complex by
    /// `(f, 0)` ([`mul_real`]).
    fn scale(self, f: f32) -> Self;
    /// `self + other` as torch adds: a complex through [`add_alpha`].
    fn plus(self, other: Self) -> Self;
    /// The element `(v, 0)` built from a coordinate or density value.
    fn from_real(v: f64) -> Self;
    /// `|x|^2` in float64 without the rounding of `|x|` (`re^2 + im^2` of a complex).
    fn norm_sq_f64(self) -> f64;
    /// `self` with each NaN part the canonical one ([`super::canon`]).
    fn canon(self) -> Self;
}

macro_rules! real_elem {
    ($($t:ty),*) => {$(
        impl Elem for $t {
            type R = $t;
            #[inline(always)]
            fn magnitude(self) -> $t {
                self.abs()
            }
            #[inline(always)]
            fn over(self, d: $t) -> $t {
                super::canon::canon(self / d)
            }
            #[inline(always)]
            fn scale(self, f: f32) -> $t {
                self * <$t>::from_f64(f64::from(f))
            }
            #[inline(always)]
            fn plus(self, other: $t) -> $t {
                self + other
            }
            #[inline(always)]
            fn from_real(v: f64) -> $t {
                <$t>::from_f64(v)
            }
            #[inline(always)]
            fn norm_sq_f64(self) -> f64 {
                let v = self.to_f64();
                v * v
            }
            #[inline(always)]
            fn canon(self) -> $t {
                super::canon::canon(self)
            }
        }
    )*};
}
real_elem!(f32, f64);

impl<T: Real> Elem for Complex<T> {
    type R = T;
    #[inline(always)]
    fn magnitude(self) -> T {
        T::hypot(self.re, self.im)
    }
    #[inline]
    fn magnitudes(src: &[Self], out: &mut [T]) {
        T::magnitudes(src, out);
    }
    #[inline(always)]
    fn over(self, d: T) -> Self {
        let r = T::from_f64(1.0) / d;
        super::canon::canon_c(Complex::new(self.re * r, self.im * r))
    }
    #[inline(always)]
    fn scale(self, f: f32) -> Self {
        mul_real(self, T::from_f64(f64::from(f)))
    }
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        add_alpha(self, other)
    }
    #[inline(always)]
    fn from_real(v: f64) -> Self {
        Complex::new(T::from_f64(v), T::ZERO)
    }
    #[inline(always)]
    fn norm_sq_f64(self) -> f64 {
        let (re, im) = (self.re.to_f64(), self.im.to_f64());
        re * re + im * im
    }
    #[inline(always)]
    fn canon(self) -> Self {
        super::canon::canon_c(self)
    }
}
