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
//! - `mean` / `median`: `data.float().mean()` / `torch.quantile(data.float(), 0.5)`, on a float32
//!   copy. The median is torch's bitwise (`select::quantile_torch`, which raises above torch's 16 Mi
//!   element limit as torch does); the mean accumulates in float64 (`math::reduce`), so it can sit
//!   1 ulp of float32 from torch's float32 cascade. Complex raises (torch drops the imaginary part).

use super::super::super::core::dtype::{BoolByte, DType, for_dtype};
use super::super::super::core::dtype::{Sample, as_bytes, cast};
use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::select::{
    Ordered, QUANTILE_MAX_ELEMS, min_max_by_threads, quantile_torch_threads,
};
use super::Real;
use super::pad::PadMode;
use super::reduce;
use num_complex::Complex;

pub trait Fill: Copy + Send + Sync + Sized {
    fn constant(v: f64) -> Result<Self>;
    fn stat(x: &[Self], want_max: bool, threads: usize) -> Result<Self>;
    /// `x.float()`: each element as torch casts it to float32.
    fn floats(x: &[Self]) -> Result<Vec<f32>>;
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
            fn floats(x: &[Self]) -> Result<Vec<f32>> {
                Ok(x.iter().map(|&v| v as f32).collect())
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
    fn floats(x: &[Self]) -> Result<Vec<f32>> {
        Ok(x.iter().map(|v| f32::from(u8::from(v.0 != 0))).collect())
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
            fn floats(x: &[Self]) -> Result<Vec<f32>> {
                Ok(x.iter().map(|&v| Real::to_f64(v) as f32).collect())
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
    fn floats(x: &[Self]) -> Result<Vec<f32>> {
        Ok(x.iter().map(|v| v.to_f32()).collect())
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
    fn floats(_: &[Self]) -> Result<Vec<f32>> {
        Err(Error::Type(
            "mean / median padding is not defined for complex data".into(),
        ))
    }
}

/// `data.float().mean()` or `torch.quantile(data.float(), 0.5)` of the whole image.
fn float_stat<T: Fill>(mode: PadMode, x: &[T], threads: usize) -> Result<f32> {
    let v = T::floats(x)?;
    if mode == PadMode::Mean {
        return reduce::mean(&v, threads);
    }
    if v.len() > QUANTILE_MAX_ELEMS {
        return Err(Error::Value("quantile() input tensor is too large".into()));
    }
    quantile_torch_threads(&v, 0.5, QUANTILE_MAX_ELEMS, threads)
}

/// The fill of `mode` for the image `x` (`value` is the constant of a constant mode).
pub fn fill_for<T: Fill>(mode: PadMode, value: f64, x: &[T], threads: usize) -> Result<T> {
    match mode {
        PadMode::Maximum => T::stat(x, true, threads),
        PadMode::Minimum => T::stat(x, false, threads),
        PadMode::Mean | PadMode::Median => T::constant(f64::from(float_stat(mode, x, threads)?)),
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
    for_dtype!(dt, T => fill_of::<T>(mode, value, src, threads).map(Some),
        [Bool, I8, U8, I16, U16, I32, I64, F16, F32, F64, C64, C128], else Ok(None))
}
