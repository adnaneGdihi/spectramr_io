//! torch's casts into float and complex, and the float16 pair encoding of `device_lift.py`
//! (`hold_as_pair`, `rebuild_from_pair`, `_paired_keys`). float64 -> float16 goes through float32.

use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::precision::PAIR_MARKER;
use num_complex::Complex;

/// A real element the plan can cast from; each conversion is torch's.
pub trait ToFloat: Copy + Send + Sync {
    fn f16(self) -> F16;
    fn f32(self) -> f32;
    fn f64(self) -> f64;
}

macro_rules! int_to_float {
    ($($t:ty),*) => {$(
        impl ToFloat for $t {
            fn f16(self) -> F16 { F16::from_f32(self as f32) }
            fn f32(self) -> f32 { self as f32 }
            fn f64(self) -> f64 { self as f64 }
        }
    )*};
}
int_to_float!(u8, i16, u16, i32);

impl ToFloat for F16 {
    fn f16(self) -> F16 {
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
    fn f16(self) -> F16 {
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
    fn f16(self) -> F16 {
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
        s.f16()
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

fn same_len(a: usize, b: usize) -> Result<()> {
    if a != b {
        return Err(Error::Value(format!("input has {a} elements, output {b}")));
    }
    Ok(())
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
    let plane: usize = shape[1..].iter().product();
    if plane > 0 {
        for (z, out) in src.chunks_exact(plane).zip(dst.chunks_exact_mut(2 * plane)) {
            let (re, im) = out.split_at_mut(plane);
            for ((r, i), v) in re.iter_mut().zip(im.iter_mut()).zip(z) {
                *r = v.re.f16();
                *i = v.im.f16();
            }
        }
    }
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
    let plane: usize = shape[2..].iter().product();
    if plane > 0 {
        for (pair, out) in src.chunks_exact(2 * plane).zip(dst.chunks_exact_mut(plane)) {
            let (re, im) = pair.split_at(plane);
            for ((o, &r), &i) in out.iter_mut().zip(re).zip(im) {
                *o = Complex::new(D::cast(r), D::cast(i));
            }
        }
    }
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
