//! The bytes of a pad's fill value for a torch dtype, as `data/volumes/patching.py::pad_image`
//! writes it: `np.pad(constant_values=v)` casts `v` to the dtype (floats round, integers
//! truncate toward zero, bool is `v != 0`, complex is `v + 0j`); `maximum` / `minimum` fill with
//! the whole image's statistic. A constant an integer dtype cannot hold, and bfloat16 (which
//! numpy, the owner's path, cannot pad), are refused by name.

use super::super::core::dtype::{BoolByte, DType};
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::core::reader::{Sample, as_bytes, cast};
use super::super::kernels::math::fill::{Fill, fill_for};
use super::super::kernels::math::pad::PadMode;
use num_complex::Complex;

fn of<T: Fill + Sample>(mode: PadMode, value: f64, src: &[u8]) -> Result<Vec<u8>> {
    let x = cast::<T>(src, src.len() / std::mem::size_of::<T>())?;
    let v = fill_for(mode, value, x, 1)?;
    Ok(as_bytes(std::slice::from_ref(&v)).to_vec())
}

/// The fill bytes of `mode` for an array of dtype `dtype` whose bytes are `src`.
pub fn fill_bytes(
    dtype: DType,
    itemsize: usize,
    mode: PadMode,
    value: f64,
    src: &[u8],
) -> Result<Vec<u8>> {
    if !mode.is_fill() {
        return Ok(vec![0; itemsize]);
    }
    match Some(dtype) {
        Some(DType::F32) => of::<f32>(mode, value, src),
        Some(DType::F64) => of::<f64>(mode, value, src),
        Some(DType::F16) => of::<F16>(mode, value, src),
        Some(DType::C64) => of::<Complex<f32>>(mode, value, src),
        Some(DType::C128) => of::<Complex<f64>>(mode, value, src),
        Some(DType::U8) => of::<u8>(mode, value, src),
        Some(DType::I16) => of::<i16>(mode, value, src),
        Some(DType::I32) => of::<i32>(mode, value, src),
        Some(DType::I64) => of::<i64>(mode, value, src),
        Some(DType::I8) => of::<i8>(mode, value, src),
        Some(DType::Bool) => of::<BoolByte>(mode, value, src),
        _ => {
            let name = format!("torch.{}", dtype.name());
            Err(Error::Unsupported(format!(
                "padding {name} data: the owner pads through numpy, which has no {name}"
            )))
        }
    }
}
