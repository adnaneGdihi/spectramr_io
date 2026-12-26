//! The marker segments that open a JPEG, JPEG-LS or JPEG 2000 stream: `0xFF`, a code, and, except
//! for the start marker, a big-endian length that counts itself.

use super::error::Error;

/// One marker segment: its code and its payload after the length.
pub struct Segment<'a> {
    pub code: u8,
    pub body: &'a [u8],
    /// Offset of the byte after the segment.
    pub end: usize,
}

/// The segment at `at`, skipping fill bytes (`0xFF`) before the code.
pub fn segment(data: &[u8], mut at: usize) -> Result<Segment<'_>, Error> {
    let short = || Error::Value("the stream ends inside its header".into());
    if data.get(at) != Some(&0xFF) {
        return Err(Error::Value(format!(
            "no marker at byte {at} of the stream"
        )));
    }
    while data.get(at) == Some(&0xFF) {
        at += 1;
    }
    let code = *data.get(at).ok_or_else(short)?;
    let len = data.get(at + 1..at + 3).ok_or_else(short)?;
    let len = usize::from(u16::from_be_bytes([len[0], len[1]]));
    if len < 2 {
        return Err(Error::Value(format!(
            "marker FF{code:02X} has length {len}"
        )));
    }
    let end = at + 1 + len;
    let body = data.get(at + 3..end).ok_or_else(short)?;
    Ok(Segment { code, body, end })
}

/// Two bytes of `b` at `i`, big-endian; a short segment raises.
pub fn be16(b: &[u8], i: usize) -> Result<usize, Error> {
    match b.get(i..i + 2) {
        Some(w) => Ok(usize::from(u16::from_be_bytes([w[0], w[1]]))),
        None => Err(Error::Value("a marker segment is too short".into())),
    }
}

/// Byte `i` of `b`; a short segment raises.
pub fn byte(b: &[u8], i: usize) -> Result<u8, Error> {
    b.get(i)
        .copied()
        .ok_or_else(|| Error::Value("a marker segment is too short".into()))
}
