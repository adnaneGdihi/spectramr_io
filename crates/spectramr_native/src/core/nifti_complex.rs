//! Scaled complex NIfTI, as nibabel's proxy applies it: each value becomes `x * slope + inter` in
//! complex128, `inter` added to the real part only (numpy's complex + float). Output is always
//! complex128, which is nibabel's dtype for both stored types. Each part is byte-swapped on its
//! own when the file's byte order differs. Sequential, no allocation: `dst` is the caller's buffer.

use super::dtype::DType;
use super::error::{Error, Result};

fn part32(b: &[u8], swap: bool) -> f64 {
    let mut a = [0u8; 4];
    a.copy_from_slice(b.get(..4).unwrap_or(&[0; 4]));
    if swap {
        a.reverse();
    }
    f64::from(f32::from_ne_bytes(a))
}

fn part64(b: &[u8], swap: bool) -> f64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(b.get(..8).unwrap_or(&[0; 8]));
    if swap {
        a.reverse();
    }
    f64::from_ne_bytes(a)
}

/// `dst[i] = [re * slope + inter, im * slope]` for the stored complex values in `src`.
pub fn scale_complex_into(
    dt: DType,
    src: &[u8],
    swap: bool,
    slope: f64,
    inter: f64,
    dst: &mut [[f64; 2]],
) -> Result<()> {
    match dt {
        DType::C64 => {
            for (o, c) in dst.iter_mut().zip(src.as_chunks::<8>().0) {
                *o = [
                    part32(c, swap) * slope + inter,
                    part32(&c[4..], swap) * slope,
                ];
            }
        }
        DType::C128 => {
            for (o, c) in dst.iter_mut().zip(src.as_chunks::<16>().0) {
                *o = [
                    part64(c, swap) * slope + inter,
                    part64(&c[8..], swap) * slope,
                ];
            }
        }
        other => {
            return Err(Error::Value(format!(
                "internal: {other:?} is not a complex NIfTI type"
            )));
        }
    }
    Ok(())
}
