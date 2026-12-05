//! The bytes of a pad's fill value for a torch dtype, as `data/volumes/patching.py::pad_image`
//! writes it: `np.pad(constant_values=v)` casts `v` to the dtype (floats round, integers
//! truncate toward zero, bool is `v != 0`, complex is `v + 0j`); `maximum` / `minimum` fill with
//! the whole image's statistic. A constant an integer dtype cannot hold, and bfloat16 (which
//! numpy, the owner's path, cannot pad), are refused by name.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::kernels::math::fill::{BoolByte, Fill, fill_for};
use super::super::super::kernels::math::pad::PadMode;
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
        "torch.int64" => of::<i64>(mode, value, src),
        "torch.int8" => of::<i8>(mode, value, src),
        "torch.bool" => of::<BoolByte>(mode, value, src),
        other => Err(Error::Unsupported(format!(
            "padding {other} data: the owner pads through numpy, which has no {other}"
        ))),
    }
}
