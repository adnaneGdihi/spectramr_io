//! The bytes of a pad's fill value for a torch dtype, as `data/volumes/patching.py::pad_image`
//! writes it: `np.pad(constant_values=v)` casts `v` to the dtype (floats round, integers
//! truncate toward zero, bool is `v != 0`, complex is `v + 0j`); `maximum` / `minimum` fill with
//! the whole image's statistic. A constant an integer dtype cannot hold, and bfloat16 (which
//! numpy, the owner's path, cannot pad), are refused by name. uint16 takes `maximum`/`minimum` as
//! `transform:pad` does (`kernels::math::fill`, the one owner), ordered as unsigned values.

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
    kernel_fill(dtype, mode, value, src, 1)?.ok_or_else(|| {
        let name = dtype.torch_name();
        Error::Unsupported(format!(
            "padding {name} data: the owner pads through numpy, which has no {name}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::{DType, PadMode, fill_bytes};

    fn fill_u16(mode: PadMode, v: &[u16]) -> u16 {
        let src: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
        let f = fill_bytes(DType::U16, 2, mode, 0.0, &src).expect("uint16 statistic fill");
        u16::from_ne_bytes([f[0], f[1]])
    }

    #[test]
    fn a_uint16_statistic_fill_is_the_unsigned_extreme_as_transform_pad_takes_it() {
        let ramp: Vec<u16> = (0..24).collect();
        assert_eq!(fill_u16(PadMode::Maximum, &ramp), 23);
        assert_eq!(fill_u16(PadMode::Minimum, &ramp), 0);
        let wide = [7, 65535, 1, 40000, 32768, 9];
        assert_eq!(fill_u16(PadMode::Maximum, &wide), 65535);
        assert_eq!(fill_u16(PadMode::Minimum, &wide), 1);
    }
}
