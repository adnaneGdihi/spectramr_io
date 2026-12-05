//! The bytes of a pad's fill value for a torch dtype, as `data/volumes/patching.py::pad_image`
//! writes it: `np.pad(constant_values=v)` casts `v` to the dtype (floats round, integers
//! truncate toward zero, bool is `v != 0`, complex is `v + 0j`); `maximum` / `minimum` fill with
//! the whole image's statistic. A constant an integer dtype cannot hold, and bfloat16 (which
//! numpy, the owner's path, cannot pad), are refused by name.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::fill::{Fill, fill_for};
use super::super::super::kernels::math::pad::PadMode;
use super::super::super::sample::half::F16;
use num_complex::Complex;

fn of<T: Fill>(mode: PadMode, value: f64, src: &[u8]) -> Result<Vec<u8>> {
    // SAFETY: `src` is the contiguous memory of a tensor of element type T.
    let (pre, x, post) = unsafe { src.align_to::<T>() };
    if !pre.is_empty() || !post.is_empty() {
        return Err(Error::Value(
            "tensor memory is not aligned for its dtype".into(),
        ));
    }
    let v = fill_for(mode, value, x, 1)?;
    let n = std::mem::size_of::<T>();
    // SAFETY: T is a plain number type; its n bytes are initialised.
    Ok(unsafe { std::slice::from_raw_parts((&v as *const T).cast::<u8>(), n) }.to_vec())
}

fn int_constant(value: f64, lo: f64, hi: f64, name: &str) -> Result<f64> {
    let t = value.trunc();
    if !(t >= lo && t <= hi) {
        return Err(Error::Value(format!(
            "pad constant {value} does not fit {name}"
        )));
    }
    Ok(t)
}

fn extreme<T: Copy + PartialOrd>(x: &[T], want_max: bool) -> Result<T> {
    let mut it = x.iter().copied();
    let first = it
        .next()
        .ok_or_else(|| Error::Value("cannot pad an empty image with a statistic".into()))?;
    Ok(it.fold(
        first,
        |a, v| if (v > a) == want_max && v != a { v } else { a },
    ))
}

fn wide<T: Copy + PartialOrd>(mode: PadMode, constant: T, src: &[u8]) -> Result<T> {
    // SAFETY: as in `of`.
    let (pre, x, post) = unsafe { src.align_to::<T>() };
    if !pre.is_empty() || !post.is_empty() {
        return Err(Error::Value(
            "tensor memory is not aligned for its dtype".into(),
        ));
    }
    match mode {
        PadMode::Maximum => extreme(x, true),
        PadMode::Minimum => extreme(x, false),
        _ => Ok(constant),
    }
}

/// The fill bytes of `mode` for a tensor of dtype `dtype` (torch's name) whose bytes are `src`.
pub fn fill_bytes(
    dtype: &str,
    itemsize: usize,
    mode: PadMode,
    value: f64,
    src: &[u8],
) -> Result<Vec<u8>> {
    if !mode.is_fill() {
        return Ok(vec![0; itemsize]);
    }
    match dtype {
        "torch.float32" => of::<f32>(mode, value, src),
        "torch.float64" => of::<f64>(mode, value, src),
        "torch.float16" => of::<F16>(mode, value, src),
        "torch.complex64" => of::<Complex<f32>>(mode, value, src),
        "torch.complex128" => of::<Complex<f64>>(mode, value, src),
        "torch.uint8" => of::<u8>(mode, value, src),
        "torch.int16" => of::<i16>(mode, value, src),
        "torch.int32" => of::<i32>(mode, value, src),
        "torch.int64" => {
            let c = int_constant(value, i64::MIN as f64, i64::MAX as f64, "int64")? as i64;
            Ok(wide::<i64>(mode, c, src)?.to_ne_bytes().to_vec())
        }
        "torch.int8" => {
            let c = int_constant(value, -128.0, 127.0, "int8")? as i8;
            Ok(wide::<i8>(mode, c, src)?.to_ne_bytes().to_vec())
        }
        "torch.bool" => Ok(vec![u8::from(
            wide::<u8>(mode, u8::from(value != 0.0), src)? != 0,
        )]),
        other => Err(Error::Unsupported(format!(
            "padding {other} data: the owner pads through numpy, which has no {other}"
        ))),
    }
}
