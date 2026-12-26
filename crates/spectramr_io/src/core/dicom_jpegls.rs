//! JPEG-LS lossless frames (ITU-T T.87 | ISO/IEC 14495-1) of 2 to 16 bits, one component, written
//! from the recommendation: gradient contexts and the median edge detecting predictor (A.3, A.4),
//! limited-length Golomb codes (A.5), run mode (A.7) and the LSE coding parameters (C.2.4.1.1).
//! Refused by name: near-lossless scans (`NEAR > 0`), mapping tables, restart intervals, and presets
//! that change MAXVAL or RESET.
//!
//! Peak memory: the decoded samples (2 bytes each) and two lines.

use super::dicom_codec::FrameSpec;
use super::dicom_jpegls_scan::{Params, scan};
use super::error::Error;
use super::jpeg_markers::{be16, byte, segment};

type Res<T> = Result<T, Error>;

fn bad<T>(msg: String) -> Res<T> {
    Err(Error::Value(format!("JPEG-LS: {msg}")))
}

/// The nonzero thresholds of an LSE preset (`MAXVAL, T1, T2, T3, RESET`), else the defaults of
/// C.2.4.1.1.1 for lossless coding.
fn params(precision: usize, lse: [usize; 5]) -> Res<Params> {
    let top = (1i32 << precision) - 1;
    let maxval = top;
    // No independent decoder at hand takes other values, so nothing could confirm them here.
    if ![0, top as usize].contains(&lse[0]) || ![0, 64].contains(&lse[4]) {
        return Err(Error::Unsupported(format!(
            "a JPEG-LS preset with MAXVAL {} and RESET {}",
            lse[0], lse[4]
        )));
    }
    let clamp = |i: i32, j: i32| if i > maxval || i < j { j } else { i };
    let [t1, t2, t3] = if maxval >= 128 {
        let f = (maxval.min(4095) + 128) / 256;
        let t1 = clamp(f + 2, 1);
        let t2 = clamp(4 * f + 3, t1);
        [t1, t2, clamp(17 * f + 4, t2)]
    } else {
        let f = 256 / (maxval + 1);
        let t1 = clamp((3 / f).max(2), 1);
        let t2 = clamp((7 / f).max(3), t1);
        [t1, t2, clamp((21 / f).max(4), t2)]
    };
    let pick = |k: usize, d: i32| if lse[k] == 0 { d } else { lse[k] as i32 };
    let p = Params {
        maxval,
        t: [pick(1, t1), pick(2, t2), pick(3, t3)],
        reset: 64,
    };
    let [a, b, c] = p.t;
    if !(1 <= a && a <= b && b <= c && c <= maxval) {
        return bad(format!("coding parameters {:?}", p.t));
    }
    Ok(p)
}

pub fn decode(data: &[u8], spec: FrameSpec) -> Res<Vec<u8>> {
    if !data.starts_with(&[0xFF, 0xD8]) {
        return bad("the frame does not start with SOI".into());
    }
    let (mut at, mut precision, mut lse) = (2, 0, [0usize; 5]);
    loop {
        let s = segment(data, at)?;
        at = s.end;
        match s.code {
            0xF7 => {
                let parts = byte(s.body, 5)?;
                if parts != 1 {
                    return bad(format!("{parts} components; only one is read"));
                }
                precision = usize::from(byte(s.body, 0)?);
                spec.check(be16(s.body, 1)?, be16(s.body, 3)?, precision)?;
            }
            0xF8 => match byte(s.body, 0)? {
                1 => {
                    for (k, v) in lse.iter_mut().enumerate() {
                        *v = be16(s.body, 1 + 2 * k)?;
                    }
                }
                id => {
                    return Err(Error::Unsupported(format!(
                        "a JPEG-LS mapping table or extension (LSE id {id})"
                    )));
                }
            },
            0xDD if s.body.iter().any(|&b| b != 0) => {
                return Err(Error::Unsupported(
                    "a restart interval in a JPEG-LS frame".into(),
                ));
            }
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return bad(format!("marker FF{:02X} is JPEG, not JPEG-LS", s.code));
            }
            0xDA if precision == 0 => return bad("a scan before the frame header".into()),
            0xDA => {
                // Ns, (component, mapping table), NEAR, interleave, point transform.
                let (table, near) = (byte(s.body, 2)?, byte(s.body, 3)?);
                if near != 0 || table != 0 {
                    return Err(Error::Unsupported(format!(
                        "a JPEG-LS scan with NEAR {near} and mapping table {table}"
                    )));
                }
                if byte(s.body, 5)? != 0 {
                    return Err(Error::Unsupported("a JPEG-LS point transform".into()));
                }
                let p = params(precision, lse)?;
                let px = scan(&data[at..], spec.rows, spec.cols, p)?;
                return Ok(spec.pack(px.into_iter()));
            }
            _ => {}
        }
    }
}
