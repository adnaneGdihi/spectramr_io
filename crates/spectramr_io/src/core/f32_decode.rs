//! Stored numbers of one dtype and byte order, read as float32 in one pass.
//!
//! `via_f64` picks the rounding path: GIFTI casts the stored value straight to float32 (numpy's
//! `asarray(dtype=float32)`), CIFTI goes through float64 first as nibabel's `get_fdata` does; the
//! two differ only for 64-bit integers above 2^53.

use super::dtype::DType;
use super::error::{Error, Result};

macro_rules! read {
    ($raw:expr, $be:expr, $via:expr, $t:ty) => {{
        let be = $be;
        let word = |c: &[u8; std::mem::size_of::<$t>()]| {
            if be {
                <$t>::from_be_bytes(*c)
            } else {
                <$t>::from_le_bytes(*c)
            }
        };
        if $via {
            $raw.as_chunks()
                .0
                .iter()
                .map(|c| (word(c) as f64) as f32)
                .collect()
        } else {
            $raw.as_chunks().0.iter().map(|c| word(c) as f32).collect()
        }
    }};
}

/// `raw` (a whole number of `dtype` values) as float32.
pub fn decode(dtype: DType, raw: &[u8], big_endian: bool, via_f64: bool) -> Result<Vec<f32>> {
    if !raw.len().is_multiple_of(dtype.size()) {
        return Err(Error::Value(format!(
            "{} bytes are not a whole number of {} values",
            raw.len(),
            dtype.name()
        )));
    }
    Ok(match dtype {
        DType::U8 => read!(raw, big_endian, via_f64, u8),
        DType::I8 => read!(raw, big_endian, via_f64, i8),
        DType::I16 => read!(raw, big_endian, via_f64, i16),
        DType::U16 => read!(raw, big_endian, via_f64, u16),
        DType::I32 => read!(raw, big_endian, via_f64, i32),
        DType::U32 => read!(raw, big_endian, via_f64, u32),
        DType::I64 => read!(raw, big_endian, via_f64, i64),
        DType::U64 => read!(raw, big_endian, via_f64, u64),
        DType::F32 => read!(raw, big_endian, via_f64, f32),
        DType::F64 => read!(raw, big_endian, via_f64, f64),
        other => {
            return Err(Error::Value(format!(
                "datatype {} cannot be read as float32",
                other.name()
            )));
        }
    })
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
