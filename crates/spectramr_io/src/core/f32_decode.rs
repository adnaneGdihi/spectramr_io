//! Stored numbers of one dtype and byte order, read as float32 in one pass on the shared cast
//! kernel (`cast_kernel.rs`).
//!
//! `via_f64` picks the rounding path: GIFTI casts the stored value straight to float32 (numpy's
//! `asarray(dtype=float32)`), CIFTI goes through float64 first as nibabel's `get_fdata` does; the
//! two differ only for 64-bit integers above 2^53.

use super::cast_kernel::cast_bytes;
use super::dtype::DType;
use super::error::{Error, Result};

/// `raw` (a whole number of `dtype` values) as float32.
pub fn decode(dtype: DType, raw: &[u8], big_endian: bool, via_f64: bool) -> Result<Vec<f32>> {
    if !raw.len().is_multiple_of(dtype.size()) {
        return Err(Error::Value(format!(
            "{} bytes are not a whole number of {} values",
            raw.len(),
            dtype.name()
        )));
    }
    let swap = big_endian != cfg!(target_endian = "big");
    // `x * 1.0 + -0.0` is exact in float64 and keeps the sign of a zero, unlike `+ 0.0`.
    let affine = via_f64.then_some((1.0, -0.0));
    let mut out = vec![0f32; raw.len() / dtype.size()];
    crate::by_src!(dtype, S => {
        cast_bytes::<S, f32>(raw, swap, &mut out, (0, 0), affine);
        Ok(out)
    }, _ => Err(Error::Value(format!(
        "datatype {} cannot be read as float32",
        dtype.name()
    ))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_byte_order_and_path() {
        let be = 1.5f32.to_be_bytes();
        assert_eq!(decode(DType::F32, &be, true, false).unwrap(), [1.5]);
        assert_eq!(
            decode(DType::I16, &(-7i16).to_le_bytes(), false, true).unwrap(),
            [-7.0]
        );
        // 2^53 + 1 rounds once to float32 directly, and twice through float64.
        let x = (1i64 << 53) + 1;
        let b = x.to_le_bytes();
        assert_eq!(decode(DType::I64, &b, false, false).unwrap(), [x as f32]);
        assert_eq!(
            decode(DType::I64, &b, false, true).unwrap(),
            [(x as f64) as f32]
        );
        let u = u64::MAX.to_le_bytes();
        assert_eq!(
            decode(DType::U64, &u, false, true).unwrap(),
            [u64::MAX as f32]
        );
        assert_eq!(
            decode(DType::F64, &(-0.0f64).to_le_bytes(), false, true).unwrap()[0].to_bits(),
            1 << 31
        );
    }

    #[test]
    fn a_ragged_buffer_and_complex_raise() {
        assert!(decode(DType::F32, &[0; 5], false, false).is_err());
        assert!(decode(DType::C64, &[0; 8], false, false).is_err());
    }
}
