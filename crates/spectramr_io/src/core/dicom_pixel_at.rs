//! A DICOM file's stored samples. When PixelData is the file's last element (the native files
//! scanners and pydicom write), its value is one `pread` from the offset the header pass recorded;
//! otherwise the file is parsed a second time to reach the element, as dicom-object 0.10 exposes no
//! PixelData offset. Both routes hand the decoder the file's bytes in the transfer syntax's order,
//! so the decoded samples are bitwise the same (`Frame::Bytes` and the parser's host-order words
//! give the same values, `dicom_pixels::decode`).

use super::dicom::{Error, Header, bad};
use super::dicom_tags::err_at;
use super::uninit;
use dicom_core::value::{PrimitiveValue, Value};
use dicom_dictionary_std::tags;
use std::fs::File;
use std::os::unix::fs::FileExt;

type Res<T> = Result<T, Error>;

/// The stored samples of one file, never copied after the read.
pub enum Samples {
    /// OB, or any value read from its offset: bytes in the transfer syntax's byte order.
    Bytes(Vec<u8>),
    /// OW: 16-bit words already in host order (the parser byte-swapped them).
    Words(Vec<u16>),
}

/// The PixelData value's offset when the file ends with that element and its length is the
/// header's sample bytes (plus the one padding byte an odd length takes). The element header is
/// checked byte for byte (tag, OB/OW VR and reserved bytes when explicit, length); anything else,
/// such as trailing padding after PixelData, is `None` and reads through the parser.
pub fn pixel_at(f: &File, have: u64, h: &Header) -> Option<u64> {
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
        f.read_exact_at(&mut el[..hlen as usize], start).ok()?;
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
            return Some(at);
        }
    }
    None
}

/// The PixelData samples of a file whose header [`super::dicom::read_header`] accepted; their
/// length is checked.
pub fn pixel_samples(h: &Header) -> Res<Samples> {
    let need = h
        .pixel_len()
        .ok_or_else(|| err_at(&h.path, "the declared image size overflows"))?;
    if let Some(at) = h.pixel_at {
        let f = File::open(&h.path).map_err(|e| err_at(&h.path, e))?;
        let mut v = Vec::with_capacity(need);
        uninit::pread_exact(&f, &mut v.spare_capacity_mut()[..need], at)
            .map_err(|e| err_at(&h.path, e))?;
        // SAFETY: pread_exact filled all `need` bytes of the spare capacity.
        unsafe { v.set_len(need) };
        return Ok(Samples::Bytes(v));
    }
    let obj = match &h.mem {
        Some(m) => m.object()?,
        None => dicom_object::open_file(&h.path).map_err(|e| err_at(&h.path, e))?,
    };
    samples_of(obj, h, need)
}

fn samples_of(mut obj: dicom_object::DefaultDicomObject, h: &Header, need: usize) -> Res<Samples> {
    let el = obj
        .take_element(tags::PIXEL_DATA)
        .map_err(|_| err_at(&h.path, "no PixelData (7FE0,0010)"))?;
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
                h.path.display()
            ));
        }
    };
    if have < need {
        let p = h.path.display();
        return bad(format!(
            "{p}: PixelData holds {have} bytes, the header needs {need}"
        ));
    }
    Ok(s)
}

#[cfg(test)]
#[path = "dicom_pixel_at_tests.rs"]
mod tests;
