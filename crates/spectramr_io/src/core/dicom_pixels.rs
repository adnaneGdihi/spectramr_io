//! Stored samples to output samples: bit masking, sign extension and the frame's rescale.

use super::dicom::{Error, Header, Samples};
use super::dicom_codec::{Fragments, FrameSpec};
use super::dicom_tags::err_at;

type Res<T> = Result<T, Error>;

/// An output sample: the stored integer itself, or `x * slope + inter` in float32 or float64.
pub trait Sample: Copy + Send + Sync + Default {
    fn put(v: i64, rescale: Option<(f64, f64)>) -> Self;
}
macro_rules! int_sample {
    ($($t:ty),*) => {$(impl Sample for $t {
        fn put(v: i64, _: Option<(f64, f64)>) -> Self { v as $t }
    })*};
}
int_sample!(u8, i8, u16, i16, u32, i32);
impl Sample for f32 {
    fn put(v: i64, rescale: Option<(f64, f64)>) -> Self {
        // NumPy's float32 recipe, no FMA: `float32(x) * float32(slope)`, then `+ float32(inter)`.
        let x = v as f32;
        rescale.map_or(x, |(s, i)| x * s as f32 + i as f32)
    }
}
impl Sample for f64 {
    fn put(v: i64, rescale: Option<(f64, f64)>) -> Self {
        // Two roundings, no FMA: `float64(x) * slope`, then `+ intercept` (PS3.3 C.11.1.1.2).
        rescale.map_or(v as f64, |(s, i)| v as f64 * s + i)
    }
}

/// One frame's stored samples.
#[derive(Clone, Copy)]
pub enum Frame<'a> {
    Bytes(&'a [u8]),
    /// 16-bit samples, host order.
    Words(&'a [u16]),
}

fn outside(h: &Header, f: usize) -> Error {
    err_at(h.path(), format!("frame {f} lies outside PixelData"))
}

/// Compressed frame `f` of a file, decoded as `spec`; errors name the file and the frame.
pub(super) fn decoded(c: &Fragments, h: &Header, f: usize, spec: FrameSpec) -> Res<Vec<u8>> {
    let v = c.frame(f, spec).ok_or_else(|| outside(h, f))?;
    v.map_err(|e| match e {
        Error::Unsupported(m) => {
            Error::Unsupported(format!("{}: frame {f}: {m}", h.path().display()))
        }
        e => err_at(h.path(), format!("frame {f}: {e}")),
    })
}

impl Samples {
    /// Normalise: OW words for a sample size other than 16 bits become a byte stream. A word's
    /// first 8-bit sample is its low byte (PS3.5 8.1.1), so 8-bit streams are little endian.
    pub(super) fn for_header(self, h: &Header) -> Samples {
        match self {
            Samples::Words(w) if h.kind().0 != 2 => {
                Samples::Bytes(if h.big_endian() && h.kind().0 != 1 {
                    w.iter().flat_map(|v| v.to_be_bytes()).collect()
                } else {
                    w.iter().flat_map(|v| v.to_le_bytes()).collect()
                })
            }
            s => s,
        }
    }

    /// `read` applied to frame `f`'s samples; out of range raises instead of panicking. A
    /// compressed frame is decoded here, on the caller's thread.
    pub fn with<T>(&self, h: &Header, f: usize, read: impl FnOnce(Frame<'_>) -> T) -> Res<T> {
        let fl = h.frame_len().unwrap_or(usize::MAX);
        let oob = || outside(h, f);
        let lo = f.checked_mul(fl).ok_or_else(oob)?;
        let hi = lo.checked_add(fl).ok_or_else(oob)?;
        match self {
            Samples::Bytes(b) => Ok(read(Frame::Bytes(b.get(lo..hi).ok_or_else(oob)?))),
            Samples::Words(w) => Ok(read(Frame::Words(w.get(lo / 2..hi / 2).ok_or_else(oob)?))),
            Samples::Coded(c) => Ok(read(Frame::Bytes(&decoded(c, h, f, h.spec())?))),
        }
    }
}

/// Decode one frame into `dst`: unused high bits masked, signed values sign-extended from
/// BitsStored, then the frame's rescale when it has one.
pub fn decode<T: Sample>(h: &Header, src: Frame, rescale: Option<(f64, f64)>, dst: &mut [T]) {
    let bits = Bits::of(h);
    match (src, h.kind().0, h.big_endian()) {
        (Frame::Words(w), _, _) => {
            for (d, &v) in dst.iter_mut().zip(w) {
                *d = T::put(bits.value(u64::from(v)), rescale);
            }
        }
        (Frame::Bytes(b), 1, _) => decode_n::<T, 1, false>(bits, b, rescale, dst),
        (Frame::Bytes(b), 2, false) => decode_n::<T, 2, false>(bits, b, rescale, dst),
        (Frame::Bytes(b), 2, true) => decode_n::<T, 2, true>(bits, b, rescale, dst),
        (Frame::Bytes(b), _, false) => decode_n::<T, 4, false>(bits, b, rescale, dst),
        (Frame::Bytes(b), _, true) => decode_n::<T, 4, true>(bits, b, rescale, dst),
    }
}

#[derive(Clone, Copy)]
struct Bits {
    mask: u64,
    sign: u64,
    signed: bool,
}

impl Bits {
    fn of(h: &Header) -> Self {
        // `Header::checked` keeps BitsStored in 1..=32.
        Bits {
            mask: (1u64 << h.bits_stored) - 1,
            sign: 1u64 << (h.bits_stored - 1),
            signed: h.signed,
        }
    }
    fn value(self, raw: u64) -> i64 {
        let v = raw & self.mask;
        if self.signed && v & self.sign != 0 {
            v as i64 - (self.mask as i64 + 1)
        } else {
            v as i64
        }
    }
}

fn decode_n<T: Sample, const N: usize, const BIG: bool>(
    bits: Bits,
    bytes: &[u8],
    rescale: Option<(f64, f64)>,
    dst: &mut [T],
) {
    for (d, c) in dst.iter_mut().zip(bytes.as_chunks::<N>().0) {
        let raw = (0..N).fold(0u64, |acc, k| {
            let shift = if BIG { 8 * (N - 1 - k) } else { 8 * k };
            acc | (u64::from(c[k]) << shift)
        });
        *d = T::put(bits.value(raw), rescale);
    }
}
