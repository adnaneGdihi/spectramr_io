//! Encapsulated (compressed) DICOM pixel data: which transfer syntaxes decode, how the fragments of
//! the PixelData element make up frames (PS3.5 A.4), and one frame decoded to little-endian samples
//! of BitsAllocated bits, which `dicom_pixels.rs` then masks, sign-extends and rescales like native
//! ones. Host-only: a file decode has no device path.
//!
//! The decoders read untrusted bytes. Each one checks the image size of its own stream against the
//! DICOM header before it allocates, and returns an error for a stream that ends early.
//! Peak memory per thread: one decoded frame (plus the working planes of the JPEG decoders).

use super::error::Error;
use super::jpeg_markers::{be16, byte};
use super::{dicom_j2k, dicom_jpeg, dicom_jpegls, dicom_rle};
use std::borrow::Cow;

type Res<T> = Result<T, Error>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Rle,
    JpegLossless,
    JpegLs,
    Jpeg2000,
}

/// The lossless syntaxes this crate decodes, all explicit VR little endian outside PixelData.
pub const CODED_SYNTAXES: [(&str, Codec); 5] = [
    ("1.2.840.10008.1.2.5", Codec::Rle),
    ("1.2.840.10008.1.2.4.57", Codec::JpegLossless), // process 14, any selection value
    ("1.2.840.10008.1.2.4.70", Codec::JpegLossless), // process 14, selection value 1
    ("1.2.840.10008.1.2.4.80", Codec::JpegLs),
    ("1.2.840.10008.1.2.4.90", Codec::Jpeg2000),
];

pub fn codec(ts: &str) -> Option<Codec> {
    let ts = ts.trim_end_matches(['\0', ' ']);
    CODED_SYNTAXES
        .iter()
        .find(|(uid, _)| *uid == ts)
        .map(|c| c.1)
}

/// A memory guard on what a compressed file may declare, not a data limit: 1024 decoded bytes per
/// stored byte, and never less than 256 MiB.
pub fn max_decoded(stored: u64) -> u64 {
    stored.saturating_mul(1024).max(1 << 28)
}

/// What the DICOM header says a frame holds.
#[derive(Clone, Copy, Debug)]
pub struct FrameSpec {
    pub rows: usize,
    pub cols: usize,
    /// Bytes per stored sample (BitsAllocated / 8).
    pub size: usize,
}

impl FrameSpec {
    pub fn pixels(self) -> usize {
        self.rows * self.cols
    }

    /// The stream's own image size and precision, refused where they contradict the header.
    pub fn check(self, rows: usize, cols: usize, precision: usize) -> Res<()> {
        if (rows, cols) != (self.rows, self.cols) {
            return Err(Error::Value(format!(
                "the compressed image is {rows} x {cols}, the header says {} x {}",
                self.rows, self.cols
            )));
        }
        if precision == 0 || precision > 8 * self.size || precision > 16 {
            return Err(Error::Value(format!(
                "the compressed samples have {precision} bits, the header allocates {}",
                8 * self.size
            )));
        }
        Ok(())
    }

    /// Samples of at most 16 bits as little-endian bytes of this size.
    pub fn pack(self, v: impl Iterator<Item = u16>) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels() * self.size);
        match self.size {
            1 => out.extend(v.map(|x| x as u8)),
            2 => v.for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            _ => v.for_each(|x| out.extend_from_slice(&u32::from(x).to_le_bytes())),
        }
        out
    }

    /// The precision of a JPEG or JPEG-LS frame header of one component, checked against `self`.
    pub fn frame_header(self, what: &str, body: &[u8]) -> Res<usize> {
        let parts = byte(body, 5)?;
        if parts != 1 {
            return Err(Error::Value(format!(
                "{what}: {parts} components; only one is read"
            )));
        }
        let precision = usize::from(byte(body, 0)?);
        self.check(be16(body, 1)?, be16(body, 3)?, precision)?;
        Ok(precision)
    }
}

/// One frame of `spec`, decoded: `spec.pixels() * spec.size` little-endian bytes.
pub fn decode_frame(codec: Codec, data: &[u8], spec: FrameSpec) -> Res<Vec<u8>> {
    let out = match codec {
        Codec::Rle => dicom_rle::decode(data, spec),
        Codec::JpegLossless => dicom_jpeg::decode(data, spec),
        Codec::JpegLs => dicom_jpegls::decode(data, spec),
        Codec::Jpeg2000 => dicom_j2k::decode(data, spec),
    }?;
    let need = spec.pixels() * spec.size;
    if out.len() != need {
        return Err(Error::Value(format!(
            "the compressed frame decodes to {} bytes, {need} are needed",
            out.len()
        )));
    }
    Ok(out)
}

/// The fragments of an encapsulated PixelData element, and which of them make up each frame.
pub struct Fragments {
    codec: Codec,
    parts: Vec<Vec<u8>>,
    /// The fragments `starts[f]..starts[f + 1]` hold frame `f`.
    starts: Vec<usize>,
}

/// Whether `part` begins a JPEG-family image (SOI, or SOC for JPEG 2000).
fn begins(codec: Codec, part: &[u8]) -> bool {
    match codec {
        Codec::Jpeg2000 => part.starts_with(&[0xFF, 0x4F]),
        _ => part.starts_with(&[0xFF, 0xD8]),
    }
}

/// Fragment indices the Basic Offset Table points at: offsets count from the first fragment's item
/// tag, and each item has an 8-byte header.
fn from_table(table: &[u32], parts: &[Vec<u8>]) -> Option<Vec<usize>> {
    let mut at = 0u64;
    let mut offsets = Vec::with_capacity(parts.len());
    for p in parts {
        offsets.push(at);
        at += 8 + p.len() as u64;
    }
    let mut starts = Vec::with_capacity(table.len() + 1);
    for &o in table {
        starts.push(offsets.binary_search(&u64::from(o)).ok()?);
    }
    let rising = starts.first() == Some(&0) && starts.windows(2).all(|w| w[0] < w[1]);
    starts.push(parts.len());
    rising.then_some(starts)
}

impl Fragments {
    /// One fragment per frame, one frame over every fragment, else the Basic Offset Table, else
    /// the fragments that begin an image; anything else raises.
    pub fn new(codec: Codec, table: &[u32], parts: Vec<Vec<u8>>, frames: usize) -> Res<Self> {
        let n = parts.len();
        let starts = if n == frames {
            Some((0..=n).collect())
        } else if frames == 1 && n > 0 {
            Some(vec![0, n])
        } else if table.len() == frames && n > frames {
            from_table(table, &parts)
        } else {
            let mut s: Vec<usize> = (0..n).filter(|&i| begins(codec, &parts[i])).collect();
            let fits = codec != Codec::Rle && s.len() == frames && s.first() == Some(&0);
            s.push(n);
            fits.then_some(s)
        };
        let starts = starts.ok_or_else(|| {
            Error::Value(format!(
                "{n} compressed fragments do not map to {frames} frames"
            ))
        })?;
        Ok(Fragments {
            codec,
            parts,
            starts,
        })
    }

    /// Frame `f` decoded, or `None` past the last frame.
    pub fn frame(&self, f: usize, spec: FrameSpec) -> Option<Res<Vec<u8>>> {
        let (a, b) = (*self.starts.get(f)?, *self.starts.get(f + 1)?);
        let data: Cow<'_, [u8]> = match &self.parts[a..b] {
            [one] => Cow::Borrowed(one),
            many => Cow::Owned(many.concat()),
        };
        Some(decode_frame(self.codec, &data, spec))
    }
}

#[cfg(test)]
#[path = "dicom_codec_tests.rs"]
mod tests;
