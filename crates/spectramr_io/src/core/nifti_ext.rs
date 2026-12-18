//! NIfTI header extensions, listed as nibabel's `Nifti1Extensions.from_fileobj` walks them: the
//! 4-byte flag after the header, then `(esize, ecode)` records, each `esize` bytes including its
//! 8 header bytes. The walk runs while at least 16 bytes of `vox_offset` remain; only the two
//! words are read, and the content is skipped, never parsed or allocated.

use super::error::{Error, Result};
use super::nifti::Header;

/// `(ecode, esize)` of every extension. `flag` is the first byte of the 4-byte flag, `start` the
/// offset just past it, `have` the bytes available and `read8(at)` the 8 bytes at `at`.
pub fn list(
    flag: u8,
    start: u64,
    vox_offset: u64,
    have: u64,
    be: bool,
    read8: impl Fn(u64) -> Result<[u8; 8]>,
) -> Result<Vec<(i64, i64)>> {
    let mut out = Vec::new();
    if flag == 0 {
        return Ok(out);
    }
    let mut size = i128::from(vox_offset) - i128::from(start);
    let mut at = start;
    while size >= 16 {
        if at.checked_add(8).is_none_or(|end| end > have) {
            return Err(Error::Value(format!(
                "failed to read the extension header at byte {at}"
            )));
        }
        let b = read8(at)?;
        let word = |i: usize| {
            let a = [b[i], b[i + 1], b[i + 2], b[i + 3]];
            i64::from(if be {
                i32::from_be_bytes(a)
            } else {
                i32::from_le_bytes(a)
            })
        };
        let (esize, ecode) = (word(0), word(4));
        if esize < 8 {
            return Err(Error::Value(format!(
                "extension at byte {at} has size {esize}, below its 8-byte header"
            )));
        }
        if at.checked_add(esize as u64).is_none_or(|end| end > have) {
            return Err(Error::Value(format!(
                "extension at byte {at} of {esize} bytes runs past the file"
            )));
        }
        out.push((ecode, esize));
        size -= i128::from(esize);
        at += esize as u64;
    }
    Ok(out)
}

fn flag_at(h: &Header) -> u64 {
    if h.version == 2 { 540 } else { 348 }
}

/// `(offset, size)` of the first extension with code `ecode`, the records of `h` being
/// `extensions` in file order; the offset is that of the record's content, past its 8 bytes.
pub fn content_of(h: &Header, extensions: &[(i64, i64)], ecode: i64) -> Option<(u64, usize)> {
    let mut at = flag_at(h) + 4;
    for &(code, size) in extensions {
        if code == ecode {
            return Some((at + 8, (size - 8) as usize));
        }
        at += size as u64;
    }
    None
}

/// The header extensions of `h`: the flag after the header, then the records, read through
/// `bytes(at, n)` (`have` bytes exist); the records stop `limit` bytes into the file. Empty when
/// the file has no room for the flag.
pub fn extensions_of(
    h: &Header,
    limit: u64,
    have: u64,
    bytes: impl Fn(u64, usize) -> Result<Vec<u8>>,
) -> Result<Vec<(i64, i64)>> {
    let flag_at = flag_at(h);
    if have < flag_at + 4 {
        return Ok(Vec::new());
    }
    let flag = bytes(flag_at, 1)?.first().copied().unwrap_or(0);
    list(flag, flag_at + 4, limit, have, h.big_endian, |at| {
        let b = bytes(at, 8)?;
        b.try_into()
            .map_err(|_| Error::Value("extension header is truncated".into()))
    })
}
