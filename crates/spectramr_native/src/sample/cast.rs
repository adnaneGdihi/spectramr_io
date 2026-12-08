//! torch's casts into float and complex, and the float16 pair encoding of `device_lift.py`
//! (`hold_as_pair`, `rebuild_from_pair`, `_paired_keys`). float64 -> float16 goes through float32.

use super::super::core::dtype::{BoolByte, DType};
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::kernels::math::elementwise::{magnitude_threads, same_len};
use super::array::Array;
use super::layout::{join_pairs, plane_after, split_pairs};
use super::precision::PAIR_MARKER;
use num_complex::Complex;

/// A real element the plan can cast from; each conversion is torch's.
pub trait ToFloat: Copy + Send + Sync {
    /// torch's float16 cast: f64 goes through f32 (`core/cast_kernel.rs::Src::to_f16_numpy` does not).
    fn f16_torch(self) -> F16;
    fn f32(self) -> f32;
    fn f64(self) -> f64;
}

macro_rules! int_to_float {
    ($($t:ty),*) => {$(
        impl ToFloat for $t {
            fn f16_torch(self) -> F16 { F16::from_f32(self as f32) }
            fn f32(self) -> f32 { self as f32 }
            fn f64(self) -> f64 { self as f64 }
        }
    )*};
}
// `as` rounds once to nearest-even, as torch's `static_cast` (int64 included: no float64 detour).
int_to_float!(u8, i8, i16, u16, i32, u32, i64, u64);

/// torch's bool: any non-zero byte is 1.
impl ToFloat for BoolByte {
    fn f16_torch(self) -> F16 {
        F16::from_f32(self.f32())
    }
    fn f32(self) -> f32 {
        f32::from(u8::from(self.0 != 0))
    }
    fn f64(self) -> f64 {
        f64::from(self.f32())
    }
}

impl ToFloat for F16 {
    fn f16_torch(self) -> F16 {
        self
    }
    fn f32(self) -> f32 {
        self.to_f32()
    }
    fn f64(self) -> f64 {
        self.to_f64()
    }
}
impl ToFloat for f32 {
    fn f16_torch(self) -> F16 {
        F16::from_f32(self)
    }
    fn f32(self) -> f32 {
        self
    }
    fn f64(self) -> f64 {
        f64::from(self)
    }
}
impl ToFloat for f64 {
    fn f16_torch(self) -> F16 {
        F16::from_f64(self)
    }
    fn f32(self) -> f32 {
        self as f32
    }
    fn f64(self) -> f64 {
        self
    }
}

/// A float element the plan can cast to.
pub trait FromFloat: Copy + Send + Sync {
    fn cast<S: ToFloat>(s: S) -> Self;
}
impl FromFloat for F16 {
    fn cast<S: ToFloat>(s: S) -> Self {
        s.f16_torch()
    }
}
impl FromFloat for f32 {
    fn cast<S: ToFloat>(s: S) -> Self {
        s.f32()
    }
}
impl FromFloat for f64 {
    fn cast<S: ToFloat>(s: S) -> Self {
        s.f64()
    }
}

/// Real -> float cast (`as_float`, the plan's `cast` of real data).
pub fn cast_real<S: ToFloat, D: FromFloat>(src: &[S], dst: &mut [D]) -> Result<()> {
    same_len(src.len(), dst.len())?;
    for (o, &v) in dst.iter_mut().zip(src) {
        *o = D::cast(v);
    }
    Ok(())
}

/// Complex -> complex cast, part by part.
pub fn cast_complex<S: ToFloat, D: FromFloat>(
    src: &[Complex<S>],
    dst: &mut [Complex<D>],
) -> Result<()> {
    same_len(src.len(), dst.len())?;
    for (o, v) in dst.iter_mut().zip(src) {
        *o = Complex::new(D::cast(v.re), D::cast(v.im));
    }
    Ok(())
}

/// torch's `x.to(complex)` of a real `src`: `(D(v), 0)` per element.
pub fn real_to_complex<S: ToFloat, D: FromFloat>(src: &[S]) -> Vec<Complex<D>> {
    let zero = D::cast(0u8);
    src.iter()
        .map(|&v| Complex::new(D::cast(v), zero))
        .collect()
}

/// Re/Im-interleaved real coils `(2C, *S)` of `shape` as complex64 `(C, *S)`, each part through
/// torch's cast to float32.
pub fn pairs_to_complex64<S: ToFloat>(src: &[S], shape: &[usize]) -> Vec<Complex<f32>> {
    let mut z = vec![Complex::new(0.0, 0.0); src.len() / 2];
    join_pairs(src, plane_after(shape, 0), &mut z, ToFloat::f32);
    z
}

/// `hold_as_pair`: `(C, *S)` complex -> `(2C, *S)` float16, real plane then imaginary plane.
pub fn hold_as_pair<S: ToFloat>(
    src: &[Complex<S>],
    shape: &[usize],
    dst: &mut [F16],
) -> Result<Vec<usize>> {
    if shape.len() < 2 {
        return Err(Error::Value(format!(
            "a held pair needs (C, *spatial), got {shape:?}"
        )));
    }
    let n = super::super::core::shape::numel(shape, 16)?;
    same_len(2 * n, dst.len())?;
    same_len(n, src.len())?;
    split_pairs(src, plane_after(shape, 0), dst, |v: S| v.f16_torch());
    let mut out = shape.to_vec();
    out[0] *= 2;
    Ok(out)
}

/// `rebuild_from_pair`: `(B, 2C, *S)` float16 -> `(B, C, *S)` complex at the compute precision.
pub fn rebuild_from_pair<D: FromFloat>(
    src: &[F16],
    shape: &[usize],
    dst: &mut [Complex<D>],
) -> Result<Vec<usize>> {
    if shape.len() < 3 {
        return Err(Error::Type(format!(
            "a held pair is a float16 (B, 2C, *spatial) tensor, got {shape:?}"
        )));
    }
    if !shape[1].is_multiple_of(2) {
        return Err(Error::Value(format!(
            "channel-stacked layout needs an even channel dim, got {shape:?}"
        )));
    }
    let n = super::super::core::shape::numel(shape, 8)?;
    same_len(n, src.len())?;
    same_len(n, 2 * dst.len())?;
    join_pairs(src, plane_after(shape, 1), dst, D::cast);
    let mut out = shape.to_vec();
    out[1] /= 2;
    Ok(out)
}

/// The keys a batch's items hold as pairs; items that disagree, or no items, raise (`_paired_keys`).
pub fn paired_keys(markers: &[&str]) -> Result<Vec<String>> {
    let mut sets: Vec<Vec<String>> = markers
        .iter()
        .map(|m| {
            let mut k: Vec<String> = m
                .split(',')
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            k.sort();
            k.dedup();
            k
        })
        .collect();
    sets.dedup();
    match sets.len() {
        1 => Ok(sets.remove(0)),
        _ => Err(Error::Value(format!(
            "{PAIR_MARKER}: the items of one batch disagree about their paired keys {sets:?}"
        ))),
    }
}

/// `x.abs()` of a complex64 or complex128 array: float32 or float64, same shape (torch's `hypot`).
/// Any other dtype raises; a caller with a real arm handles it before calling.
pub fn magnitude(x: &Array<'_>, threads: usize) -> Result<Array<'static>> {
    match x.dtype() {
        DType::C64 => {
            let mut m = vec![0f32; x.len()];
            magnitude_threads(x.view::<Complex<f32>>()?, &mut m, threads)?;
            Array::owned(x.shape(), m)
        }
        DType::C128 => {
            let mut m = vec![0f64; x.len()];
            magnitude_threads(x.view::<Complex<f64>>()?, &mut m, threads)?;
            Array::owned(x.shape(), m)
        }
        d => Err(Error::Type(format!(
            "the magnitude of a complex array, not torch.{}",
            d.name()
        ))),
    }
}
