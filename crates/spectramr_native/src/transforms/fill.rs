//! The bytes of a pad's fill value for a torch dtype, as `data/volumes/patching.py::pad_image`
//! writes it: `np.pad(constant_values=v)` casts `v` to the dtype (floats round, integers
//! truncate toward zero, bool is `v != 0`, complex is `v + 0j`); `maximum` / `minimum` fill with
//! the whole image's statistic. A constant an integer dtype cannot hold, and bfloat16 (which
//! numpy, the owner's path, cannot pad), are refused by name.

use super::super::core::dtype::{DType, for_dtype};
use super::super::core::error::{Error, Result};
use super::super::core::reader::{Sample, as_bytes, cast};
use super::super::kernels::math::fill::{Fill, fill_for};
use super::super::kernels::math::pad::PadMode;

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
    let refuse = || {
        let name = dtype.torch_name();
        Err(Error::Unsupported(format!(
            "padding {name} data: the owner pads through numpy, which has no {name}"
        )))
    };
    for_dtype!(dtype, T => of::<T>(mode, value, src),
        [F32, F64, F16, C64, C128, U8, I16, I32, I64, I8, Bool], else refuse())
}
