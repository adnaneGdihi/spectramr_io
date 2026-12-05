//! `.npz` as `numpy.savez_compressed` (deflated) or `numpy.savez` (stored) lays it out through
//! Python's `zipfile`: one `<key>.npy` member per array in the given order, each local header
//! carrying a forced ZIP64 extra and rewritten in place with the CRC and sizes once the member is
//! written; then the central directory and the end record (ZIP64 end records only past
//! `zipfile`'s limits). Member bytes are `npy_writer`'s, so each inflates to `numpy.save`'s file.
//!
//! Differences from numpy, pinned in `tests/test_writers_npz.py`: the member date is fixed at
//! 1980-01-01 00:00 (numpy stamps the local time), and the deflate stream is zlib-rs level 6,
//! not CPython's zlib level 6, so compressed bytes differ while the inflated bytes are equal.
//! Signatures are the reader's (`npz.rs`).
//!
//! Peak memory: one gather chunk + the deflate state (~300 KiB); members are streamed.

use super::dtype::DType;
use super::error::{Error, Result};
use super::npy_writer;
use super::npz::{CENTRAL, END, END64, END64_LOCATOR, LOCAL};
use super::publish::write_err;
use super::strided::View;
use flate2::Compression;
use flate2::write::DeflateEncoder;
use std::io::{self, Seek, SeekFrom, Write};

/// `zipfile.ZIP64_LIMIT` and `ZIP_FILECOUNT_LIMIT`.
const LIMIT: u64 = (1 << 31) - 1;
const COUNT_LIMIT: usize = (1 << 16) - 1;
/// ZIP64's version: the forced ZIP64 extra raises `zipfile`'s versions to it for every member.
const VERSION64: u16 = 45;
/// `zipfile` on POSIX: made by Unix, mode `?rw-------`.
const MADE_BY_UNIX: u8 = 3;
const EXTERNAL_ATTR: u32 = 0o600 << 16;
/// 1980-01-01 00:00:00 in MS-DOS form.
const DOS_DATE: u16 = (1 << 5) | 1;
const DOS_TIME: u16 = 0;
/// zlib's `Z_DEFAULT_COMPRESSION`, which `zipfile` uses when no level is given.
const DEFLATE_LEVEL: u32 = 6;

/// One array to store under `key` (`key.npy`).
pub struct Member<'a> {
    pub key: &'a str,
    pub view: &'a View<'a>,
    pub dtype: DType,
    pub big: bool,
}

struct Entry {
    name: Vec<u8>,
    flags: u16,
    method: u16,
    crc: u32,
    packed: u64,
    size: u64,
    offset: u64,
}

/// Counts and checksums the uncompressed member bytes on their way to `inner`.
struct Tally<W> {
    inner: W,
    crc: flate2::Crc,
    // `Crc::amount` is a u32 and wraps past 4 GiB.
    n: u64,
}

impl<W> Tally<W> {
    fn new(inner: W) -> Self {
        Tally {
            inner,
            crc: flate2::Crc::new(),
            n: 0,
        }
    }
}

impl<W: Write> Write for Tally<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(b)?;
        self.crc.update(&b[..n]);
        self.n += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// The local header; with the forced ZIP64 extra, `zipfile` stores both sizes as 0xFFFFFFFF.
fn local(e: &Entry) -> Vec<u8> {
    let mut h = Vec::with_capacity(30 + e.name.len() + 20);
    h.extend_from_slice(&LOCAL.to_le_bytes());
    h.extend_from_slice(&VERSION64.to_le_bytes());
    h.extend_from_slice(&e.flags.to_le_bytes());
    h.extend_from_slice(&e.method.to_le_bytes());
    h.extend_from_slice(&DOS_TIME.to_le_bytes());
    h.extend_from_slice(&DOS_DATE.to_le_bytes());
    h.extend_from_slice(&e.crc.to_le_bytes());
    h.extend_from_slice(&[0xFF; 8]);
    h.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
    h.extend_from_slice(&20u16.to_le_bytes());
    h.extend_from_slice(&e.name);
    // The forced ZIP64 extra: tag 1, 16 bytes, uncompressed then compressed size.
    h.extend_from_slice(&1u16.to_le_bytes());
    h.extend_from_slice(&16u16.to_le_bytes());
    h.extend_from_slice(&e.size.to_le_bytes());
    h.extend_from_slice(&e.packed.to_le_bytes());
    h
}

fn central(e: &Entry) -> Vec<u8> {
    let mut extra: Vec<u64> = Vec::new();
    let wide = e.size > LIMIT || e.packed > LIMIT;
    if wide {
        extra.extend([e.size, e.packed]);
    }
    if e.offset > LIMIT {
        extra.push(e.offset);
    }
    let clip = |v: u64, on: bool| if on { u32::MAX } else { v as u32 };
    let mut h = Vec::new();
    h.extend_from_slice(&CENTRAL.to_le_bytes());
    h.extend_from_slice(&[VERSION64 as u8, MADE_BY_UNIX]);
    h.extend_from_slice(&VERSION64.to_le_bytes());
    h.extend_from_slice(&e.flags.to_le_bytes());
    h.extend_from_slice(&e.method.to_le_bytes());
    h.extend_from_slice(&DOS_TIME.to_le_bytes());
    h.extend_from_slice(&DOS_DATE.to_le_bytes());
    h.extend_from_slice(&e.crc.to_le_bytes());
    h.extend_from_slice(&clip(e.packed, wide).to_le_bytes());
    h.extend_from_slice(&clip(e.size, wide).to_le_bytes());
    h.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
    let extra_len = if extra.is_empty() {
        0
    } else {
        4 + 8 * extra.len()
    };
    h.extend_from_slice(&(extra_len as u16).to_le_bytes());
    h.extend_from_slice(&[0; 6]); // comment length, disk number, internal attributes
    h.extend_from_slice(&EXTERNAL_ATTR.to_le_bytes());
    h.extend_from_slice(&clip(e.offset, e.offset > LIMIT).to_le_bytes());
    h.extend_from_slice(&e.name);
    if !extra.is_empty() {
        h.extend_from_slice(&1u16.to_le_bytes());
        h.extend_from_slice(&((8 * extra.len()) as u16).to_le_bytes());
        extra
            .iter()
            .for_each(|v| h.extend_from_slice(&v.to_le_bytes()));
    }
    h
}

fn end(count: usize, size: u64, offset: u64, at: u64) -> Vec<u8> {
    let mut h = Vec::new();
    if count > COUNT_LIMIT || offset > LIMIT || size > LIMIT {
        h.extend_from_slice(&END64.to_le_bytes());
        h.extend_from_slice(&44u64.to_le_bytes());
        h.extend_from_slice(&[
            VERSION64 as u8,
            0,
            VERSION64 as u8,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        for v in [count as u64, count as u64, size, offset] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        h.extend_from_slice(&END64_LOCATOR.to_le_bytes());
        h.extend_from_slice(&0u32.to_le_bytes());
        h.extend_from_slice(&at.to_le_bytes());
        h.extend_from_slice(&1u32.to_le_bytes());
    }
    let n = count.min(0xFFFF) as u16;
    h.extend_from_slice(&END.to_le_bytes());
    h.extend_from_slice(&[0; 4]);
    h.extend_from_slice(&n.to_le_bytes());
    h.extend_from_slice(&n.to_le_bytes());
    h.extend_from_slice(&(size.min(u32::MAX as u64) as u32).to_le_bytes());
    h.extend_from_slice(&(offset.min(u32::MAX as u64) as u32).to_le_bytes());
    h.extend_from_slice(&0u16.to_le_bytes());
    h
}

/// The archive to `out` (positioned at its start); `deflate` as `savez_compressed`.
pub fn write<W: Write + Seek>(out: &mut W, members: &[Member], deflate: bool) -> Result<()> {
    let werr = write_err("npz");
    let mut entries: Vec<Entry> = Vec::with_capacity(members.len());
    for m in members {
        let name = format!("{}.npy", m.key);
        if entries.iter().any(|e| e.name == name.as_bytes()) {
            return Err(Error::Value(format!("npz key {:?} given twice", m.key)));
        }
        let flags = if name.is_ascii() { 0 } else { 0x800 };
        let offset = out.stream_position().map_err(&werr)?;
        let mut e = Entry {
            name: name.into_bytes(),
            flags,
            method: if deflate { 8 } else { 0 },
            crc: 0,
            packed: 0,
            size: 0,
            offset,
        };
        out.write_all(&local(&e)).map_err(&werr)?;
        let start = out.stream_position().map_err(&werr)?;
        let (crc, size) = if deflate {
            let z = DeflateEncoder::new(&mut *out, Compression::new(DEFLATE_LEVEL));
            let mut t = Tally::new(z);
            npy_writer::write(&mut t, m.view, m.dtype, m.big)?;
            t.inner.finish().map_err(&werr)?;
            (t.crc.sum(), t.n)
        } else {
            let mut t = Tally::new(&mut *out);
            npy_writer::write(&mut t, m.view, m.dtype, m.big)?;
            (t.crc.sum(), t.n)
        };
        let stop = out.stream_position().map_err(&werr)?;
        (e.crc, e.size, e.packed) = (crc, size, stop - start);
        out.seek(SeekFrom::Start(offset)).map_err(&werr)?;
        out.write_all(&local(&e)).map_err(&werr)?;
        out.seek(SeekFrom::Start(stop)).map_err(&werr)?;
        entries.push(e);
    }
    let dir = out.stream_position().map_err(&werr)?;
    for e in &entries {
        out.write_all(&central(e)).map_err(&werr)?;
    }
    let at = out.stream_position().map_err(&werr)?;
    out.write_all(&end(entries.len(), at - dir, dir, at))
        .map_err(&werr)
}

#[cfg(test)]
#[path = "npz_writer_tests.rs"]
mod tests;
