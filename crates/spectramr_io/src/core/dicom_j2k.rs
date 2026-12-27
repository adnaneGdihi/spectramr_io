//! JPEG 2000 lossless frames (ITU-T T.800, reversible 5/3 wavelet) of up to 16 bits, decoded by
//! `hayro-jpeg2000` (pure Rust, no unsafe code). This module checks the codestream's SIZ and COD
//! segments first: one component of the header's size, the reversible wavelet, and a bounded number
//! of tiles. The decoder works in f32, which holds the integers of a 16-bit image exactly.

use super::dicom_codec::FrameSpec;
use super::error::Error;
use super::jpeg_markers::{be16, byte, segment};
use hayro_jpeg2000::{DecodeSettings, DecoderContext, Image};
use std::panic::{AssertUnwindSafe, catch_unwind};

type Res<T> = Result<T, Error>;

/// A memory guard: more tiles than this hold a handful of pixels each.
const MAX_TILES: usize = 1 << 16;

fn bad<T>(msg: String) -> Res<T> {
    Err(Error::Value(format!("JPEG 2000: {msg}")))
}

fn be32(b: &[u8], i: usize) -> Res<usize> {
    Ok(be16(b, i)? << 16 | be16(b, i + 2)?)
}

/// `(precision, signed)` of the only component, after the checks above.
fn check(data: &[u8], spec: FrameSpec) -> Res<(usize, bool)> {
    if !data.starts_with(&[0xFF, 0x4F]) {
        return bad("the frame is not a codestream (no SOC marker)".into());
    }
    let siz = segment(data, 2)?;
    if siz.code != 0x51 {
        return bad("SIZ does not follow SOC".into());
    }
    let b = siz.body;
    let (x1, y1, x0, y0) = (be32(b, 2)?, be32(b, 6)?, be32(b, 10)?, be32(b, 14)?);
    let (tw, th) = (be32(b, 18)?, be32(b, 22)?);
    let parts = be16(b, 34)?;
    let (ssiz, dx, dy) = (byte(b, 36)?, byte(b, 37)?, byte(b, 38)?);
    if parts != 1 || (dx, dy) != (1, 1) {
        return bad(format!(
            "{parts} components at {dx} x {dy} subsampling; only one full component is read"
        ));
    }
    let precision = usize::from(ssiz & 0x7F) + 1;
    spec.check(y1.saturating_sub(y0), x1.saturating_sub(x0), precision)?;
    if tw == 0 || th == 0 || x1.div_ceil(tw).saturating_mul(y1.div_ceil(th)) > MAX_TILES {
        return bad(format!("tiles of {tw} x {th} on a {x1} x {y1} grid"));
    }
    let mut at = siz.end;
    loop {
        let s = segment(data, at)?;
        match s.code {
            // COD: Scod, then progression, layers (2), colour transform, levels, block w and h,
            // style, wavelet.
            0x52 if byte(s.body, 9)? == 1 => return Ok((precision, ssiz & 0x80 != 0)),
            0x52 => return bad("the irreversible wavelet is not lossless".into()),
            0x90 => return bad("no COD segment in the main header".into()),
            _ => at = s.end,
        }
    }
}

pub fn decode(data: &[u8], spec: FrameSpec) -> Res<Vec<u8>> {
    let (precision, signed) = check(data, spec)?;
    let settings = DecodeSettings {
        strict: true,
        ..DecodeSettings::default()
    };
    // `hayro-jpeg2000` adds the unsigned level shift to signed samples as well.
    let shift = if signed { 1i32 << (precision - 1) } else { 0 };
    let run = || {
        let image = Image::new(data, &settings)?;
        let mut ctx = DecoderContext::default();
        let out = image.decode(&mut ctx)?;
        let px = out.components().first().map_or(&[][..], |c| c.samples());
        Ok(spec.pack(px.iter().map(|&v| (v.round() as i32 - shift) as u16)))
    };
    let done: Result<_, hayro_jpeg2000::DecodeError> = match catch_unwind(AssertUnwindSafe(run)) {
        Ok(r) => r,
        Err(_) => return bad("the decoder failed on a malformed codestream".into()),
    };
    done.or_else(|e| bad(e.to_string()))
}
