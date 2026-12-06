//! The output cast's typed path (`cast_output.rs`): a C-contiguous, native-endian, aligned source
//! of a float32/float64 or integer dtype, one monomorphised branch-free loop per (source, target)
//! pair, compiled per instruction set and split over threads in `elementwise::CHUNK` pieces.
//!
//! Same arithmetic as the element path: integer sources clip in their own type (`check` has proved
//! the bounds fit it); float sources clip, round half to even by adding and removing 1.5 * 2^p,
//! and convert with a saturating `as i32`, which gives NaN 0 (`NanRule::Zero`). A NaN only sets a
//! flag; under `NanRule::Raise` the caller then re-runs the element path for its exact error.
//! float16 and bool sources, unaligned, strided and big-endian views take the element path. With
//! an affine, each element is first `x as f64 * scale + offset` (numpy's two roundings).
//!
//! Each element depends on its input only, so the bytes do not depend on the thread count.
//! Peak memory: the output only.

use super::super::core::dtype::DType;
use super::super::core::half::F16;
use super::super::core::scoped_par;
use super::super::core::strided::View;
use super::super::kernels::math::elementwise::CHUNK;
use super::cast_output::{NanRule, Out};
use multiversion::multiversion;

/// A source element type the typed path takes.
pub trait Src: Copy + Send + Sync {
    fn to_f64(self) -> f64;
    fn to_f32(self) -> f32;
    fn to_f16(self) -> F16;
    /// The value clipped to `[lo, hi]` and rounded half to even, and whether it was NaN.
    fn to_int(self, lo: i32, hi: i32) -> (i32, bool);
}

macro_rules! int_src {
    ($($t:ty),*) => {$(
        impl Src for $t {
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn to_f32(self) -> f32 {
                self as f32
            }
            #[inline(always)]
            fn to_f16(self) -> F16 {
                F16::from_f32(self as f32)
            }
            #[inline(always)]
            fn to_int(self, lo: i32, hi: i32) -> (i32, bool) {
                let (l, h) = (lo as $t, hi as $t);
                let c = if self < l { l } else if self > h { h } else { self };
                (c as i32, false)
            }
        }
    )*};
}
int_src!(i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! float_src {
    ($($t:ty => $rne:expr, $f16:path),*) => {$(
        impl Src for $t {
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn to_f32(self) -> f32 {
                self as f32
            }
            #[inline(always)]
            fn to_f16(self) -> F16 {
                $f16(self)
            }
            #[inline(always)]
            fn to_int(self, lo: i32, hi: i32) -> (i32, bool) {
                let (l, h) = (lo as $t, hi as $t);
                // Comparisons, not `max`/`min`, so the loop vectorises; NaN passes through both.
                let c = if self < l { l } else { self };
                let c = if c > h { h } else { c };
                (((c + $rne) - $rne) as i32, self.is_nan())
            }
        }
    )*};
}
float_src!(f32 => 12_582_912.0f32, F16::from_f32_numpy, f64 => 6_755_399_441_055_744.0f64, F16::from_f64_numpy);

/// A target element type.
pub trait Dst: Copy + Send {
    fn of<S: Src>(s: S, lo: i32, hi: i32) -> (Self, bool);
}

impl Dst for f32 {
    #[inline(always)]
    fn of<S: Src>(s: S, _: i32, _: i32) -> (Self, bool) {
        (s.to_f32(), false)
    }
}

impl Dst for F16 {
    #[inline(always)]
    fn of<S: Src>(s: S, _: i32, _: i32) -> (Self, bool) {
        (s.to_f16(), false)
    }
}

impl Dst for i16 {
    #[inline(always)]
    fn of<S: Src>(s: S, lo: i32, hi: i32) -> (Self, bool) {
        let (v, n) = s.to_int(lo, hi);
        (v as i16, n)
    }
}

impl Dst for u16 {
    #[inline(always)]
    fn of<S: Src>(s: S, lo: i32, hi: i32) -> (Self, bool) {
        let (v, n) = s.to_int(lo, hi);
        (v as u16, n)
    }
}

/// One chunk of `pre` then the cast; returns whether any value was NaN.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn chunk<S: Src, T: Src, D: Dst, F: Fn(S) -> T>(
    src: &[S],
    dst: &mut [D],
    lo: i32,
    hi: i32,
    pre: F,
) -> bool {
    let mut nan = false;
    for (o, &x) in dst.iter_mut().zip(src) {
        let (v, n) = D::of(pre(x), lo, hi);
        *o = v;
        nan |= n;
    }
    nan
}

/// The NaN the caller must report through the element path.
pub struct NanSeen;

fn run<S: Src, D: Dst>(
    src: &[S],
    dst: &mut [D],
    (lo, hi): (i32, i32),
    nan: NanRule,
    affine: Option<(f64, f64)>,
    threads: usize,
) -> Result<(), NanSeen> {
    let n = scoped_par::threads_for(dst, threads);
    scoped_par::try_for_each_run(dst, CHUNK, n, |first, out| {
        let s = &src[first * CHUNK..first * CHUNK + out.len()];
        for (d, s) in out.chunks_mut(CHUNK).zip(s.chunks(CHUNK)) {
            let seen = match affine {
                None => chunk(s, d, lo, hi, |x| x),
                Some((a, b)) => chunk(s, d, lo, hi, |x: S| x.to_f64() * a + b),
            };
            if seen && nan == NanRule::Raise {
                return Err(NanSeen);
            }
        }
        Ok(())
    })
}

/// `bytes` as `&[S]` when aligned for `S`.
fn typed<S: Src>(bytes: &[u8]) -> Option<&[S]> {
    let (size, ptr) = (std::mem::size_of::<S>(), bytes.as_ptr());
    if !(ptr as usize).is_multiple_of(std::mem::align_of::<S>()) {
        return None;
    }
    // SAFETY: `ptr` is aligned for `S`, the slice covers `len / size` whole elements of `bytes`
    // (borrowed for the same lifetime), and every bit pattern is a valid integer or float.
    Some(unsafe { std::slice::from_raw_parts(ptr.cast::<S>(), bytes.len() / size) })
}

fn by_target<S: Src>(
    bytes: &[u8],
    out: &mut Out,
    b: (i32, i32),
    nan: NanRule,
    affine: Option<(f64, f64)>,
    threads: usize,
) -> Option<Result<(), NanSeen>> {
    let s = typed::<S>(bytes)?;
    let (a, t) = (affine, threads);
    Some(match out {
        Out::F16(d) => run(s, d, b, nan, a, t),
        Out::F32(d) => run(s, d, b, nan, a, t),
        Out::I16(d) => run(s, d, b, nan, a, t),
        Out::U16(d) => run(s, d, b, nan, a, t),
    })
}

/// The typed cast of a native-endian `view` into `out` (refusals checked by the caller), or `None`
/// when the view, the source dtype or the output length is not one the typed path takes. `bounds`
/// are the integer target's.
pub fn cast(
    view: &View,
    src: DType,
    nan: NanRule,
    out: &mut Out,
    bounds: (i32, i32),
    affine: Option<(f64, f64)>,
    threads: usize,
) -> Option<Result<(), NanSeen>> {
    let len = match out {
        Out::F16(d) => d.len(),
        Out::F32(d) => d.len(),
        Out::I16(d) => d.len(),
        Out::U16(d) => d.len(),
    };
    if view.is_empty() || len != view.len() {
        return None;
    }
    let bytes = view.as_c_bytes()?;
    let (b, a, t) = (bounds, affine, threads);
    match src {
        DType::I8 => by_target::<i8>(bytes, out, b, nan, a, t),
        DType::U8 => by_target::<u8>(bytes, out, b, nan, a, t),
        DType::I16 => by_target::<i16>(bytes, out, b, nan, a, t),
        DType::U16 => by_target::<u16>(bytes, out, b, nan, a, t),
        DType::I32 => by_target::<i32>(bytes, out, b, nan, a, t),
        DType::U32 => by_target::<u32>(bytes, out, b, nan, a, t),
        DType::I64 => by_target::<i64>(bytes, out, b, nan, a, t),
        DType::U64 => by_target::<u64>(bytes, out, b, nan, a, t),
        DType::F32 => by_target::<f32>(bytes, out, b, nan, a, t),
        DType::F64 => by_target::<f64>(bytes, out, b, nan, a, t),
        _ => None,
    }
}

#[cfg(test)]
#[path = "cast_output_fast_tests.rs"]
mod tests;
