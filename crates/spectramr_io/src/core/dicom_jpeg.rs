//! JPEG lossless frames (ITU-T T.81 process 14, SOF3) of 2 to 16 bits: the marker segments are
//! checked here, the entropy decode is `jpeg-decoder`'s, the crate's one JPEG decoder
//! (`jpeg_read.rs`). A lossy process under a lossless syntax, a restart interval and a point
//! transform are refused by name: `jpeg-decoder` 0.3 does not reset its left-neighbour predictor at
//! a restart and shifts its predictions twice.

use super::dicom_codec::FrameSpec;
use super::error::Error;
use super::jpeg_markers::{be16, byte, segment};
use jpeg_decoder::{Decoder, PixelFormat};

type Res<T> = Result<T, Error>;

fn bad<T>(msg: String) -> Res<T> {
    Err(Error::Value(format!("JPEG lossless: {msg}")))
}

/// Checks SOF3, DRI and SOS before anything is sized by them.
fn check(data: &[u8], spec: FrameSpec) -> Res<()> {
    if !data.starts_with(&[0xFF, 0xD8]) {
        return bad("the frame does not start with SOI".into());
    }
    let (mut at, mut sized) = (2, false);
    loop {
        let s = segment(data, at)?;
        at = s.end;
        match s.code {
            0xC3 => {
                let parts = byte(s.body, 5)?;
                if parts != 1 {
                    return bad(format!("{parts} components; only one is read"));
                }
                let p = usize::from(byte(s.body, 0)?);
                spec.check(be16(s.body, 1)?, be16(s.body, 3)?, p)?;
                sized = true;
            }
            0xC0..=0xCF if !matches!(s.code, 0xC4 | 0xC8 | 0xCC) => {
                return bad(format!("process SOF{} is not lossless", s.code & 15));
            }
            0xDD if be16(s.body, 0)? != 0 => {
                return Err(Error::Unsupported(
                    "a restart interval in a JPEG lossless frame".into(),
                ));
            }
            0xDA if !sized => return bad("a scan before the frame header".into()),
            0xDA => {
                let pt = byte(s.body, 5)? & 15;
                if pt != 0 {
                    return Err(Error::Unsupported(format!(
                        "point transform {pt} in a JPEG lossless frame"
                    )));
                }
                return Ok(());
            }
            _ => {}
        }
    }
}

pub fn decode(data: &[u8], spec: FrameSpec) -> Res<Vec<u8>> {
    check(data, spec)?;
    let fail = |e: jpeg_decoder::Error| Error::Value(format!("JPEG lossless: {e}"));
    let mut d = Decoder::new(data);
    let px = d.decode().map_err(fail)?;
    match d.info().map(|i| i.pixel_format) {
        Some(PixelFormat::L8) => Ok(spec.pack(px.iter().map(|&v| u16::from(v)))),
        Some(PixelFormat::L16) => {
            let words = px.as_chunks::<2>().0;
            Ok(spec.pack(words.iter().map(|w| u16::from_ne_bytes(*w))))
        }
        f => bad(format!("decoded as {f:?}")),
    }
}
