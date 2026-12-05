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

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::half::F16;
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

macro_rules! int_fill {
    ($($t:ty),*) => {$(
        impl Fill for $t {
            fn constant(v: f64) -> Result<Self> {
                let t = v.trunc();
                if !(t >= <$t>::MIN as f64 && t <= <$t>::MAX as f64) {
                    return Err(Error::Value(format!(
                        "pad constant {v} does not fit {}", stringify!($t)
                    )));
                }
                Ok(t as $t)
            }
            fn stat(x: &[Self], want_max: bool, _threads: usize) -> Result<Self> {
                let it = x.iter().copied();
                if want_max { it.max() } else { it.min() }.ok_or_else(|| empty(want_max))
            }
        }
    )*};
}
int_fill!(u8, i16, u16, i32);

impl Fill for f32 {
    fn constant(v: f64) -> Result<Self> {
        Ok(v as f32)
    }
    fn stat(x: &[Self], want_max: bool, threads: usize) -> Result<Self> {
        if want_max {
            reduce::max(x, threads)
        } else {
            reduce::min(x, threads)
        }
    }
}

impl Fill for f64 {
    fn constant(v: f64) -> Result<Self> {
        Ok(v)
    }
    fn stat(x: &[Self], want_max: bool, threads: usize) -> Result<Self> {
        if want_max {
            reduce::max(x, threads)
        } else {
            reduce::min(x, threads)
        }
    }
}

impl Fill for F16 {
    fn constant(v: f64) -> Result<Self> {
        Ok(F16::from_f64(v))
    }
    fn stat(x: &[Self], want_max: bool, _threads: usize) -> Result<Self> {
        let mut best: Option<F16> = None;
        for &v in x {
            if v.is_nan() {
                return Ok(v);
            }
            best = Some(match best {
                Some(b) if (v.to_f32() > b.to_f32()) != want_max || v.to_f32() == b.to_f32() => b,
                _ => v,
            });
        }
        best.ok_or_else(|| empty(want_max))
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
