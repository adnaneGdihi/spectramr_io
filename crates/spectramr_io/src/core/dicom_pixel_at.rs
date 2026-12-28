//! A DICOM source's stored samples. When PixelData is the source's last element (the native files
//! scanners and pydicom write), its value is one read from the offset the header pass recorded,
//! from a file or a buffer alike; otherwise the source is parsed a second time to reach the
//! element, as dicom-object 0.10 exposes no PixelData offset. Both routes hand the decoder the
//! bytes in the transfer syntax's order, 8-bit samples in big-endian OW words put back in sample
//! order, so the decoded samples are bitwise the same (`Frame::Bytes` and the parser's host-order
//! words give the same values, `dicom_pixels::decode`).
//!
//! Compressed PixelData always goes through the parser, which splits it into fragments
//! (`dicom_codec.rs`), whatever the selection. A mosaic's tiles are laid out as frames here.

use super::dicom::{Error, Header, bad};
use super::dicom_bytes::parse;
use super::dicom_codec::{Codec, Fragments, FrameSpec, codec};
use super::dicom_mosaic::untile;
use super::dicom_pixels::{Frame, decoded};
use super::dicom_source::Handle;
use super::dicom_tags::err_at;
use dicom_core::value::{PrimitiveValue, Value};
use dicom_dictionary_std::tags;

type Res<T> = Result<T, Error>;

/// The stored samples of one file, never copied after the read.
pub enum Samples {
    /// OB, or any value read from its offset: bytes in the transfer syntax's byte order.
    Bytes(Vec<u8>),
    /// OW: 16-bit words already in host order (the parser byte-swapped them).
    Words(Vec<u16>),
    /// Compressed frames, decoded one at a time by [`Samples::with`].
    Coded(Fragments),
}

/// The PixelData value's offset, and whether its byte pairs are swapped (8-bit samples in
/// big-endian OW words), when the source ends with that element and its length is the
/// header's sample bytes (plus the one padding byte an odd length takes). The element header is
/// checked byte for byte (tag, OB/OW VR and reserved bytes when explicit, length); anything else,
/// such as trailing padding after PixelData, is `None` and reads through the parser.
pub fn pixel_at(src: &Handle<'_>, have: u64, h: &Header) -> Option<(u64, bool)> {
    if codec(&h.ts).is_some() {
        return None;
    }
    let need = h.pixel_len()? as u64;
    let explicit = h.ts.trim_end_matches(['\0', ' ']) != "1.2.840.10008.1.2";
    let big = h.big_endian();
    let (tag, hlen): ([u8; 4], u64) = match (big, explicit) {
        (true, _) => ([0x7F, 0xE0, 0x00, 0x10], 12),
        (false, true) => ([0xE0, 0x7F, 0x10, 0x00], 12),
        (false, false) => ([0xE0, 0x7F, 0x10, 0x00], 8),
    };
    for len in [need, need + 1] {
        if len % 2 != 0 {
            continue;
        }
        let at = have.checked_sub(len)?;
        let start = at.checked_sub(hlen)?;
        let mut el = [0u8; 12];
        src.read_at(&mut el[..hlen as usize], start).ok()?;
        let word = |b: &[u8]| {
            let w = <[u8; 4]>::try_from(b).ok()?;
            Some(if big {
                u32::from_be_bytes(w)
            } else {
                u32::from_le_bytes(w)
            })
        };
        let ok = el[..4] == tag
            && if explicit {
                matches!(&el[4..6], b"OB" | b"OW")
                    && el[6..8] == [0, 0]
                    && word(&el[8..12])? as u64 == len
            } else {
                word(&el[4..8])? as u64 == len
            };
        if ok {
            return Some((at, big && el[5] == b'W' && h.kind().0 == 1));
        }
    }
    None
}

/// Bytes `lo..lo + n` of the PixelData value at `at`, in sample order.
fn stored(src: &Handle<'_>, h: &Header, at: u64, lo: usize, n: usize) -> Res<Vec<u8>> {
    if !h.swapped_pairs {
        return src.read_vec(at + lo as u64, n);
    }
    // Whole words: the value has an even length, so the last one is in it.
    let start = lo & !1;
    let mut v = src.read_vec(at + start as u64, (lo + n).next_multiple_of(2) - start)?;
    for pair in v.as_chunks_mut::<2>().0 {
        pair.swap(0, 1);
    }
    v.drain(..lo - start);
    v.truncate(n);
    Ok(v)
}

/// `read` applied to frame `f < h.frames`, the only one read; `at` is [`Header::pixel_at`].
pub fn with_frame<T>(
    src: &Handle<'_>,
    h: &Header,
    at: u64,
    f: usize,
    read: impl FnOnce(Frame<'_>) -> T,
) -> Res<T> {
    let n = h.frame_len().unwrap_or(usize::MAX);
    Ok(read(Frame::Bytes(&stored(src, h, at, f * n, n)?)))
}

/// The PixelData samples of a source whose header [`super::dicom::read_header`] accepted; their
/// length is checked.
pub fn pixel_samples(h: &Header) -> Res<Samples> {
    let need = h
        .pixel_len()
        .ok_or_else(|| err_at(h.path(), "the declared image size overflows"))?;
    let src = h.src.open()?;
    let s = match h.pixel_at {
        Some(at) => Samples::Bytes(stored(&src, h, at, 0, need)?),
        None => samples_of(parse(&src, &h.framing, false)?, h, need)?,
    };
    let s = s.for_header(h);
    Ok(if h.tiles == 0 { s } else { untile(s, h) })
}

fn samples_of(mut obj: dicom_object::DefaultDicomObject, h: &Header, need: usize) -> Res<Samples> {
    let el = obj
        .take_element(tags::PIXEL_DATA)
        .map_err(|_| err_at(h.path(), "no PixelData (7FE0,0010)"))?;
    if let Some(c) = codec(&h.ts) {
        return coded(c, el.into_value(), h);
    }
    let (s, have) = match el.into_value() {
        Value::Primitive(PrimitiveValue::U8(b)) => {
            let n = b.len();
            (Samples::Bytes(b.into_vec()), n)
        }
        Value::Primitive(PrimitiveValue::U16(w)) => {
            let n = w.len().saturating_mul(2);
            (Samples::Words(w.into_vec()), n)
        }
        _ => {
            return bad(format!(
                "{}: PixelData is not a native byte array",
                h.path().display()
            ));
        }
    };
    if have < need {
        let p = h.path().display();
        return bad(format!(
            "{p}: PixelData holds {have} bytes, the header needs {need}"
        ));
    }
    Ok(s)
}

fn coded<I>(c: Codec, v: Value<I>, h: &Header) -> Res<Samples> {
    let Value::PixelSequence(seq) = v else {
        return bad(format!(
            "{}: PixelData of a compressed transfer syntax is not encapsulated",
            h.path().display()
        ));
    };
    let (table, parts) = seq.into_parts();
    // A mosaic is one stored image, whatever number of slices it holds.
    let images = if h.tiles == 0 { h.frames } else { 1 };
    let c = Fragments::new(c, &table, parts.into_vec(), images).map_err(|e| err_at(h.path(), e))?;
    if h.tiles == 0 {
        return Ok(Samples::Coded(c));
    }
    let whole = FrameSpec {
        rows: h.rows * h.tiles,
        cols: h.cols * h.tiles,
        ..h.spec()
    };
    Ok(Samples::Bytes(decoded(&c, h, 0, whole)?))
}

#[cfg(test)]
#[path = "dicom_pixel_at_tests.rs"]
mod tests;
