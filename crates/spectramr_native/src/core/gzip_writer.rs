//! gzip encoding for the NIfTI writer: libdeflate members with a fixed header (MTIME 0, no name),
//! so one thread gives reproducible bytes. `compress`/`write_file` write exactly the path given
//! (publishing belongs to `shared.utils.safe_io.atomic_publish`); `Members` streams a writer's
//! bytes as fixed `MIN_BLOCK` members, so its output depends on the data and level only and
//! memory stays at `threads` blocks in and out.

use super::error::Error;
use super::scoped_par;
use libdeflater::{CompressionLvl, Compressor};
use std::fs;
use std::io::{self, Write};
use std::path::Path;

/// Smallest block of a multi-member stream; smaller blocks cost ratio for no speed.
pub const MIN_BLOCK: usize = 1 << 20;

pub fn check_level(level: i64) -> Result<CompressionLvl, String> {
    if !(1..=12).contains(&level) {
        return Err(format!("level must be in 1..=12, got {level}"));
    }
    CompressionLvl::new(level as i32)
        .map_err(|e| format!("libdeflate rejected level {level}: {e:?}"))
}

fn member(lvl: CompressionLvl, data: &[u8]) -> Result<Vec<u8>, String> {
    let mut c = Compressor::new(lvl);
    let mut out = vec![0u8; c.gzip_compress_bound(data.len())];
    let n = c
        .gzip_compress(data, &mut out)
        .map_err(|e| format!("gzip compression failed: {e}"))?;
    out.truncate(n);
    Ok(out)
}

/// Block length for `threads`: the whole input for one thread, else >= MIN_BLOCK. The output
/// depends on `(data, level, threads)` only, never on how many threads compress it.
pub fn block_len(len: usize, threads: usize) -> usize {
    if threads <= 1 {
        len.max(1)
    } else {
        MIN_BLOCK.max(len.div_ceil(threads))
    }
}

/// One gzip member (`threads == 1`) or concatenated members compressed in parallel.
pub fn compress(data: &[u8], level: i64, threads: usize) -> Result<Vec<u8>, String> {
    let lvl = check_level(level)?;
    if threads == 0 {
        return Err("threads must be >= 1, got 0".into());
    }
    let block = block_len(data.len(), threads);
    if data.len() <= block {
        return member(lvl, data);
    }
    // Scoped threads, not the global rayon pool: a pool inherited across `fork` has no threads.
    let blocks: Vec<&[u8]> = data.chunks(block).collect();
    let parts = scoped_par::try_map(&blocks, |chunk| member(lvl, chunk).map_err(Error::Value))
        .map_err(|e| e.to_string())?;
    Ok(parts.concat())
}

/// A `Write` that gzips into `out` as one member per `MIN_BLOCK` of input, `threads` blocks
/// compressed at a time. `finish` writes the last member (an empty one for empty input).
pub struct Members<W: Write> {
    out: W,
    lvl: CompressionLvl,
    threads: usize,
    buf: Vec<u8>,
    members: usize,
}

impl<W: Write> Members<W> {
    pub fn new(out: W, level: i64, threads: usize) -> Result<Self, String> {
        if threads == 0 {
            return Err("threads must be >= 1, got 0".into());
        }
        Ok(Members {
            out,
            lvl: check_level(level)?,
            threads,
            buf: Vec::new(),
            members: 0,
        })
    }

    /// Compress and write the whole blocks held, and the tail too when `last`.
    fn drain(&mut self, last: bool) -> io::Result<()> {
        let whole = self.buf.len() / MIN_BLOCK * MIN_BLOCK;
        let end = if last { self.buf.len() } else { whole };
        if end > 0 || (last && self.members == 0) {
            let blocks: Vec<&[u8]> = match end {
                0 => vec![&[]],
                n => self.buf[..n].chunks(MIN_BLOCK).collect(),
            };
            let lvl = self.lvl;
            let parts = scoped_par::try_map(&blocks, |b| member(lvl, b).map_err(Error::Value))
                .map_err(|e| io::Error::other(e.to_string()))?;
            for p in &parts {
                self.out.write_all(p)?;
            }
            self.members += parts.len();
            self.buf.drain(..end);
        }
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<W> {
        self.drain(true)?;
        Ok(self.out)
    }
}

impl<W: Write> Write for Members<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let room = self.threads * MIN_BLOCK - self.buf.len();
        let n = data.len().min(room);
        self.buf.extend_from_slice(&data[..n]);
        if self.buf.len() == self.threads * MIN_BLOCK {
            self.drain(false)?;
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

/// Create or truncate `path`, write `bytes` and fsync the file. Atomic publication is the
/// caller's job (`shared.utils.safe_io.atomic_publish` passes its temp path here).
pub fn write_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = fs::File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[cfg(test)]
#[path = "gzip_writer_tests.rs"]
mod tests;
