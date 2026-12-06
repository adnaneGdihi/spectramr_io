//! The bytes of a pad's fill value for a torch dtype, as `data/volumes/patching.py::pad_image`
//! writes it: `np.pad(constant_values=v)` casts `v` to the dtype (floats round, integers
//! truncate toward zero, bool is `v != 0`, complex is `v + 0j`); `maximum` / `minimum` fill with
//! the whole image's statistic. A constant an integer dtype cannot hold, and bfloat16 (which
//! numpy, the owner's path, cannot pad), are refused by name; uint16 takes a constant (numpy
//! truncates) and refuses `maximum`/`minimum` with torch's text (no `max_all` for UInt16).

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::math::fill::fill_bytes as kernel_fill;
use super::super::kernels::math::pad::PadMode;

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
    if dtype == DType::U16 && matches!(mode, PadMode::Maximum | PadMode::Minimum) {
        // The owner's statistic is torch's `max()`/`min()`, which uint16 does not implement.
        let op = if mode == PadMode::Maximum {
            "max_all"
        } else {
            "min_all"
        };
        return Err(Error::Unsupported(format!(
            "\"{op}\" not implemented for 'UInt16'"
        )));
    }
    kernel_fill(dtype, mode, value, src, 1)?.ok_or_else(|| {
        let name = format!("torch.{}", dtype.name());
        Error::Unsupported(format!(
            "padding {name} data: the owner pads through numpy, which has no {name}"
        ))
    })
}
