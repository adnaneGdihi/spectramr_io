//! The fill value of a constant or statistic pad, per element type, as the owner computes it
//! (`patching.py::_constant_for` + `pad_image`).
//!
//! - Floating data takes `F.pad(value=v)`: `v` rounded to the dtype (float16 through float32).
//! - Integer data takes `np.pad(constant_values=v)`: numpy assigns the float by truncation toward
//!   zero. A NaN, infinite or out-of-range constant (where numpy's cast is undefined and warns) is
//!   refused here instead of imitated.
//! - Complex data takes numpy's path too (`is_floating_point()` is False): `v + 0j`.
//! - `maximum` / `minimum`: the whole image's statistic (all channels), NaN when one is present;
//!   complex raises as torch's `max` does, and an empty image raises.

use super::super::super::core::dtype::{BoolByte, DType};
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::core::reader::{Sample, as_bytes, cast};
use super::super::select::{Ordered, min_max_by_threads};
use super::pad::PadMode;
use super::reduce;
use num_complex::Complex;

pub trait Fill: Copy + Send + Sync + Sized {
    fn constant(v: f64) -> Result<Self>;
    fn stat(x: &[Self], want_max: bool, threads: usize) -> Result<Self>;
}

fn empty(want_max: bool) -> Error {
    let n = if want_max { "max" } else { "min" };
    Error::Value(format!(
        "{n}(): Expected reduction dim to be specified for input.numel() == 0"
    ))
}

/// The whole image's maximum or minimum under the crate's one extremum rule (`select::min_max_by`).
fn stat_by<T: Copy + Send + Sync, K: Ordered>(
    x: &[T],
    want_max: bool,
    threads: usize,
    key: impl Fn(T) -> K + Sync,
) -> Result<T> {
    let (lo, hi) = min_max_by_threads(x, threads, key).ok_or_else(|| empty(want_max))?;
    Ok(if want_max { hi } else { lo })
}

macro_rules! int_fill {
    ($($t:ty => $name:literal),*) => {$(
        impl Fill for $t {
            fn constant(v: f64) -> Result<Self> {
                let t = v.trunc();
                if !(t >= <$t>::MIN as f64 && t <= <$t>::MAX as f64) {
                    return Err(Error::Value(format!("pad constant {v} does not fit {}", $name)));
                }
                Ok(t as $t)
            }
            fn stat(x: &[Self], want_max: bool, threads: usize) -> Result<Self> {
                stat_by(x, want_max, threads, |v| v)
            }
        }
    )*};
}
int_fill!(u8 => "u8", i16 => "i16", u16 => "u16", i32 => "i32", i8 => "int8", i64 => "int64",
    u32 => "uint32", u64 => "uint64");

/// A torch bool: a constant is `v != 0`, and the statistic is normalised to 0 or 1.
impl Fill for BoolByte {
    fn constant(v: f64) -> Result<Self> {
        Ok(BoolByte(u8::from(v != 0.0)))
    }
    fn stat(x: &[Self], want_max: bool, threads: usize) -> Result<Self> {
        let b = stat_by(x, want_max, threads, |v: BoolByte| v.0)?;
        Ok(BoolByte(u8::from(b.0 != 0)))
    }
}

macro_rules! float_fill {
    ($($t:ty),*) => {$(
        impl Fill for $t {
            fn constant(v: f64) -> Result<Self> {
                Ok(v as $t)
            }
            fn stat(x: &[Self], want_max: bool, threads: usize) -> Result<Self> {
                if want_max { reduce::max(x, threads) } else { reduce::min(x, threads) }
            }
        }
    )*};
}
float_fill!(f32, f64);

impl Fill for F16 {
    fn constant(v: f64) -> Result<Self> {
        Ok(F16::from_f64(v))
    }
    fn stat(x: &[Self], want_max: bool, threads: usize) -> Result<Self> {
        stat_by(x, want_max, threads, F16::to_f32)
    }
}

impl<T: Fill + Default> Fill for Complex<T> {
    fn constant(v: f64) -> Result<Self> {
        Ok(Complex::new(T::constant(v)?, T::default()))
    }
    fn stat(_: &[Self], _: bool, _: usize) -> Result<Self> {
        Err(Error::Type(
            "maximum / minimum padding is not defined for complex data".into(),
        ))
    }
}

/// The fill of `mode` for the image `x` (`value` is the constant of a constant mode).
pub fn fill_for<T: Fill>(mode: PadMode, value: f64, x: &[T], threads: usize) -> Result<T> {
    match mode {
        PadMode::Maximum => T::stat(x, true, threads),
        PadMode::Minimum => T::stat(x, false, threads),
        _ => T::constant(value),
    }
}

fn fill_of<T: Fill + Sample>(
    mode: PadMode,
    value: f64,
    src: &[u8],
    threads: usize,
) -> Result<Vec<u8>> {
    let x = cast::<T>(src, src.len() / std::mem::size_of::<T>())?;
    let v = fill_for(mode, value, x, threads)?;
    Ok(as_bytes(std::slice::from_ref(&v)).to_vec())
}

/// The bytes of one `dt` element holding the fill of `mode` over the image whose bytes are `src`
/// (a constant mode reads no `src`); `None` for a dtype no pad serves (each caller names it).
pub fn fill_bytes(
    dt: DType,
    mode: PadMode,
    value: f64,
    src: &[u8],
    threads: usize,
) -> Result<Option<Vec<u8>>> {
    let f = match dt {
        DType::Bool => fill_of::<BoolByte>,
        DType::I8 => fill_of::<i8>,
        DType::U8 => fill_of::<u8>,
        DType::I16 => fill_of::<i16>,
        DType::U16 => fill_of::<u16>,
        DType::I32 => fill_of::<i32>,
        DType::I64 => fill_of::<i64>,
        DType::F16 => fill_of::<F16>,
        DType::F32 => fill_of::<f32>,
        DType::F64 => fill_of::<f64>,
        DType::C64 => fill_of::<Complex<f32>>,
        DType::C128 => fill_of::<Complex<f64>>,
        _ => return Ok(None),
    };
    f(mode, value, src, threads).map(Some)
}
