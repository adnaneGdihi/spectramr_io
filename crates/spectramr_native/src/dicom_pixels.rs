//! Stored samples to output samples: bit masking, sign extension, rescale, and the strided copy
//! of a selection out of one decoded file.

use super::dicom::Header;
use super::dicom_plan::Dim;

/// An output sample: the stored integer itself, or `x * slope + inter` in float64.
pub trait Sample: Copy + Send + Sync + Default {
    fn put(v: i64, rescale: Option<(f64, f64)>) -> Self;
}
macro_rules! int_sample {
    ($($t:ty),*) => {$(impl Sample for $t {
        fn put(v: i64, _: Option<(f64, f64)>) -> Self { v as $t }
    })*};
}
int_sample!(u8, i8, u16, i16, u32, i32);
impl Sample for f64 {
    fn put(v: i64, rescale: Option<(f64, f64)>) -> Self {
        // Two roundings, no FMA: numpy does `astype(float64) * slope` then `+= inter`.
        rescale.map_or(v as f64, |(s, i)| v as f64 * s + i)
    }
}

/// Decode a whole file's samples into `dst`: unused high bits masked, signed values sign-extended
/// from BitsStored (pydicom 3's native decoder does both).
pub fn decode<T: Sample>(h: &Header, bytes: &[u8], dst: &mut [T]) {
    match (h.kind().0, h.big_endian()) {
        (1, _) => decode_n::<T, 1, false>(h, bytes, dst),
        (2, false) => decode_n::<T, 2, false>(h, bytes, dst),
        (2, true) => decode_n::<T, 2, true>(h, bytes, dst),
        (_, false) => decode_n::<T, 4, false>(h, bytes, dst),
        (_, true) => decode_n::<T, 4, true>(h, bytes, dst),
    }
}

fn decode_n<T: Sample, const N: usize, const BIG: bool>(h: &Header, bytes: &[u8], dst: &mut [T]) {
    let mask = (1u64 << h.bits_stored) - 1;
    let sign = 1u64 << (h.bits_stored - 1);
    let (signed, r) = (h.signed, h.rescale());
    for (d, c) in dst.iter_mut().zip(bytes.as_chunks::<N>().0) {
        let raw = (0..N).fold(0u64, |acc, k| {
            let shift = if BIG { 8 * (N - 1 - k) } else { 8 * k };
            acc | (u64::from(c[k]) << shift)
        });
        let v = raw & mask;
        let v = if signed && v & sign != 0 {
            v as i64 - (mask as i64 + 1)
        } else {
            v as i64
        };
        *d = T::put(v, r);
    }
}

/// Copy the `dims` selection of `src` (C order, `shape`) into `dst`.
pub fn gather<T: Copy>(src: &[T], shape: &[usize], dims: &[Dim], dst: &mut [T]) {
    let mut strides = vec![1usize; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * shape[k + 1];
    }
    let mut pos = vec![0usize; dims.len()];
    for d in dst.iter_mut() {
        *d = src[pos
            .iter()
            .zip(dims)
            .zip(&strides)
            .map(|((&p, dim), s)| dim.idx[p] * s)
            .sum::<usize>()];
        for k in (0..dims.len()).rev() {
            pos[k] += 1;
            if pos[k] < dims[k].idx.len() {
                break;
            }
            pos[k] = 0;
        }
    }
}
