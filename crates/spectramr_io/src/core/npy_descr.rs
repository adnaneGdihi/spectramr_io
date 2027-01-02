//! A numpy `descr` (`<f4`, `|S3`) to its element type, byte order and text width.

use super::dtype::{DType, NPY_CODES};
use super::error::{Error, Result};

/// The code unit and the width of a text `descr`, and whether it is stored big-endian.
pub(super) fn parse_text(descr: &str) -> Option<(DType, usize, bool)> {
    let (big, code) = split_order(descr);
    let unit = match code.as_bytes().first()? {
        b'U' => DType::U32,
        b'S' => DType::U8,
        _ => return None,
    };
    let width = code[1..].parse().ok().filter(|&n| n > 0)?;
    Some((unit, width, big))
}

/// Whether `descr` is stored big-endian, and its type code.
fn split_order(descr: &str) -> (bool, &str) {
    let (order, code) = match descr.as_bytes().first() {
        Some(b'<' | b'>' | b'|' | b'=') => descr.split_at(1),
        _ => ("=", descr),
    };
    let big = order == ">" || (order == "=" && cfg!(target_endian = "big"));
    (big, code)
}

/// `descr` to the element type and whether it is stored big-endian.
pub(super) fn parse_descr(descr: &str) -> Result<(DType, bool)> {
    let (big, code) = split_order(descr);
    let found = NPY_CODES
        .iter()
        .find(|r| r.0 == code || (code == "?" && r.1 == DType::Bool));
    let dtype = match found.map(|r| r.1) {
        Some(d) => d,
        _ => {
            let what = match code.as_bytes().first() {
                Some(b'O') => "object arrays need pickle, which this reader never runs",
                Some(b'U') => "unicode strings",
                Some(b'S' | b'a') => "byte strings",
                Some(b'V') => "void/structured records",
                Some(b'M' | b'm') => "datetime64/timedelta64",
                Some(b'f' | b'c' | b'g') => "this float width (longdouble)",
                _ => "this dtype",
            };
            return Err(Error::Unsupported(format!("dtype {descr:?}: {what}")));
        }
    };
    Ok((dtype, big))
}
