//! The zip container of `.npz`: the central directory (ZIP64 included, since `numpy.savez` forces
//! ZIP64 records), one member by name, its data stored (read in place) or deflated (decoded as a
//! forward stream, `npz_stream.rs`). Encryption and every other compression method raise.

use super::error::{Error, Result};
use super::le::{u16_at, u32_at, u64_at};
use super::limits::inflate_bound;
use super::npz_stream::Stream;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// Zip record signatures, read here and written by `npz_writer.rs`.
pub(super) const LOCAL: u32 = 0x0403_4b50;
pub(super) const CENTRAL: u32 = 0x0201_4b50;
pub(super) const END: u32 = 0x0605_4b50;
pub(super) const END64: u32 = 0x0606_4b50;
pub(super) const END64_LOCATOR: u32 = 0x0706_4b50;

/// One array of the archive, sizes and offsets from the central directory.
#[derive(Clone)]
pub struct Member {
    pub key: String,
    pub(super) method: u16,
    packed: u64,
    pub size: u64,
    local: u64,
}

pub enum Bytes {
    /// Stored: the file and the offset of the member's first byte.
    Stored(File, u64),
    Deflated(Box<Stream>),
}

fn corrupt(what: &str) -> Error {
    Error::Value(format!("corrupt .npz (zip): {what}"))
}

/// `n` bytes at `at`, refused before allocating when they run past `len`, the file's length.
fn read(file: &File, len: u64, at: u64, n: u64) -> Result<Vec<u8>> {
    if at.checked_add(n).is_none_or(|end| end > len) {
        return Err(corrupt(&format!(
            "{n} bytes at {at} run past the end ({len} bytes)"
        )));
    }
    let mut b = vec![0u8; n as usize];
    file.read_exact_at(&mut b, at)?;
    Ok(b)
}

/// `(entries, size, offset)` of the central directory, from the end records.
fn directory(file: &File, len: u64) -> Result<(u64, u64, u64)> {
    let tail_len = len.min(22 + 65535);
    let tail = read(file, len, len - tail_len, tail_len)?;
    let at = (0..tail.len().saturating_sub(21))
        .rev()
        .find(|&i| u32_at(&tail, i) == END)
        .ok_or_else(|| corrupt("no end-of-central-directory record"))?;
    let e = &tail[at..];
    let (n, size, off) = (u16_at(e, 10), u32_at(e, 12), u32_at(e, 16));
    if n != u16::MAX && size != u32::MAX && off != u32::MAX {
        return Ok((n.into(), size.into(), off.into()));
    }
    // ZIP64: the locator sits just before the end record and points at the ZIP64 end record.
    let locator = (len - tail_len + at as u64)
        .checked_sub(20)
        .ok_or_else(|| corrupt("no ZIP64 locator"))?;
    let l = read(file, len, locator, 20)?;
    if u32_at(&l, 0) != END64_LOCATOR {
        return Err(corrupt("no ZIP64 locator"));
    }
    let z = read(file, len, u64_at(&l, 8), 56)?;
    if u32_at(&z, 0) != END64 {
        return Err(corrupt("no ZIP64 end record"));
    }
    Ok((u64_at(&z, 32), u64_at(&z, 40), u64_at(&z, 48)))
}

/// The ZIP64 extra field overrides each 32-bit field saturated at `u32::MAX`, in this order.
fn zip64(extra: &[u8], fields: [&mut u64; 3]) -> Result<()> {
    let mut i = 0;
    while i + 4 <= extra.len() {
        let (id, n) = (u16_at(extra, i), usize::from(u16_at(extra, i + 2)));
        let body = extra
            .get(i + 4..i + 4 + n)
            .ok_or_else(|| corrupt("extra field"))?;
        if id == 1 {
            let mut at = 0;
            for f in fields.into_iter().filter(|f| **f == u64::from(u32::MAX)) {
                *f = u64_at(
                    body.get(at..at + 8).ok_or_else(|| corrupt("ZIP64 field"))?,
                    0,
                );
                at += 8;
            }
            return Ok(());
        }
        i += 4 + n;
    }
    Ok(())
}

pub fn members(file: &File) -> Result<Vec<Member>> {
    let len = file.metadata()?.len();
    let (n, size, off) = directory(file, len)?;
    let cd = read(file, len, off, size)?;
    let mut out = Vec::new();
    let mut i = 0;
    for _ in 0..n {
        let h = cd
            .get(i..i + 46)
            .ok_or_else(|| corrupt("directory entry"))?;
        if u32_at(h, 0) != CENTRAL {
            return Err(corrupt("directory entry signature"));
        }
        if u16_at(h, 8) & 1 != 0 {
            return Err(Error::Unsupported("encrypted .npz members".into()));
        }
        let (nl, xl, cl) = (
            u16_at(h, 28) as usize,
            u16_at(h, 30) as usize,
            u16_at(h, 32) as usize,
        );
        let name = cd
            .get(i + 46..i + 46 + nl)
            .ok_or_else(|| corrupt("member name"))?;
        let extra = cd
            .get(i + 46 + nl..i + 46 + nl + xl)
            .ok_or_else(|| corrupt("extra"))?;
        let (mut packed, mut size, mut local) = (
            u32_at(h, 20).into(),
            u32_at(h, 24).into(),
            u32_at(h, 42).into(),
        );
        zip64(extra, [&mut size, &mut packed, &mut local])?;
        let name = String::from_utf8_lossy(name);
        out.push(Member {
            key: name.strip_suffix(".npy").unwrap_or(&name).to_owned(),
            method: u16_at(h, 10),
            packed,
            size,
            local,
        });
        i += 46 + nl + xl + cl;
    }
    Ok(out)
}

/// The member named `key` (with or without `.npy`), or the only one when `key` is `None`.
pub fn member(file: &File, path: &Path, key: Option<&str>) -> Result<Member> {
    let mut all = members(file)?;
    let names: Vec<String> = all.iter().map(|m| m.key.clone()).collect();
    let pick = match key {
        Some(k) => {
            let k = k.strip_suffix(".npy").unwrap_or(k);
            all.iter().position(|m| m.key == k).ok_or_else(|| {
                Error::Key(format!(
                    "{} has no array {k:?}; arrays: {names:?}",
                    path.display()
                ))
            })?
        }
        None if all.len() == 1 => 0,
        None => {
            return Err(Error::Value(format!(
                "{} holds arrays {names:?}; name one with key=",
                path.display()
            )));
        }
    };
    Ok(all.swap_remove(pick))
}

/// The member's bytes in `file` (the archive, already open): in place when stored, inflated when
/// deflated.
pub fn read_member(file: File, m: &Member) -> Result<Bytes> {
    let len = file.metadata()?.len();
    let head = read(&file, len, m.local, 30)?;
    if u32_at(&head, 0) != LOCAL {
        return Err(corrupt("local header signature"));
    }
    let data = m.local + 30 + u64::from(u16_at(&head, 26)) + u64::from(u16_at(&head, 28));
    match m.method {
        0 if m.packed == m.size => {
            if data.checked_add(m.size).is_none_or(|end| end > len) {
                return Err(corrupt(&format!(
                    "member {:?} runs past the end of the file",
                    m.key
                )));
            }
            Ok(Bytes::Stored(file, data))
        }
        8 => {
            // DEFLATE expands at most 1032:1: a larger declared size is corrupt, not allocated.
            if m.size > inflate_bound(m.packed) {
                return Err(corrupt(&format!(
                    "member {:?} declares {} bytes from {}",
                    m.key, m.size, m.packed
                )));
            }
            if data.checked_add(m.packed).is_none_or(|end| end > len) {
                return Err(corrupt(&format!(
                    "member {:?} runs past the end of the file",
                    m.key
                )));
            }
            Ok(Bytes::Deflated(Box::new(Stream::new(
                file, data, m.packed, m.size,
            )?)))
        }
        0 => Err(corrupt("stored member whose sizes differ")),
        other => Err(Error::Unsupported(format!(
            "zip compression method {other}"
        ))),
    }
}

/// The offset of a stored member's first byte, read from the file's own bytes (a mapping) with no
/// I/O; `None` when the member is deflated.
pub fn stored_in(file: &[u8], m: &Member) -> Result<Option<u64>> {
    let head = usize::try_from(m.local)
        .ok()
        .and_then(|a| file.get(a..a.checked_add(30)?))
        .ok_or_else(|| corrupt("local header runs past the end"))?;
    if u32_at(head, 0) != LOCAL {
        return Err(corrupt("local header signature"));
    }
    let data = m.local + 30 + u64::from(u16_at(head, 26)) + u64::from(u16_at(head, 28));
    match m.method {
        0 if m.packed == m.size => {
            if data
                .checked_add(m.size)
                .is_none_or(|end| end > file.len() as u64)
            {
                return Err(corrupt(&format!(
                    "member {:?} runs past the end of the file",
                    m.key
                )));
            }
            Ok(Some(data))
        }
        8 => Ok(None),
        0 => Err(corrupt("stored member whose sizes differ")),
        other => Err(Error::Unsupported(format!(
            "zip compression method {other}"
        ))),
    }
}
