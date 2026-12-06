//! The bytes of a pad's fill value for a torch dtype, as `data/volumes/patching.py::pad_image`
//! writes it: `np.pad(constant_values=v)` casts `v` to the dtype (floats round, integers
//! truncate toward zero, bool is `v != 0`, complex is `v + 0j`); `maximum` / `minimum` fill with
//! the whole image's statistic. A constant an integer dtype cannot hold, and bfloat16 (which
//! numpy, the owner's path, cannot pad), are refused by name.

use super::super::super::core::dtype::{DType, for_dtype};
use super::super::super::core::error::{Error, Result};
use super::super::super::core::reader::{Sample, as_bytes, cast};
use super::super::super::kernels::math::fill::{Fill, fill_for};
use super::super::super::kernels::math::pad::PadMode;

fn of<T: Fill + Sample>(mode: PadMode, value: f64, src: &[u8]) -> Result<Vec<u8>> {
    let x = cast::<T>(src, src.len() / std::mem::size_of::<T>())?;
    let v = fill_for(mode, value, x, 1)?;
    Ok(as_bytes(std::slice::from_ref(&v)).to_vec())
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
    let refuse = || {
        Err(Error::Unsupported(format!(
            "padding {dtype} data: the owner pads through numpy, which has no {dtype}"
        )))
    };
    let Some(d) = DType::from_torch_name(dtype) else {
        return refuse();
    };
    for_dtype!(d, T => of::<T>(mode, value, src),
        [F32, F64, F16, C64, C128, U8, I16, I32, I64, I8, Bool], else refuse())
}
