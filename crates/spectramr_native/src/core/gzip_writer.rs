//! gzip encoding for the NIfTI writer: libdeflate members with a fixed header (MTIME 0, no name),
//! so one thread gives reproducible bytes. `Members` streams a writer's bytes as fixed `MIN_BLOCK`
//! members, so its output depends on the data and level only and memory stays at `threads`
//! blocks in and out.

use super::error::Error;
use super::scoped_par;
use libdeflater::{CompressionLvl, Compressor};
use std::io::{self, Write};

/// Smallest block of a multi-member stream; smaller blocks cost ratio for no speed.
pub const MIN_BLOCK: usize = 1 << 20;

/// Most compressing threads; each holds a block in and out (about 2 MiB).
pub const MAX_THREADS: usize = 64;

/// `threads` in `1..=MAX_THREADS`.
pub fn check_threads(threads: usize) -> Result<usize, String> {
    if !(1..=MAX_THREADS).contains(&threads) {
        return Err(format!(
            "threads must be in 1..={MAX_THREADS}, got {threads}"
        ));
    }
    Ok(threads)
}

pub fn check_level(level: i64) -> Result<CompressionLvl, String> {
    if !(1..=12).contains(&level) {
        return Err(format!("level must be in 1..=12, got {level}"));
    }
    CompressionLvl::new(level as i32)
        .map_err(|e| format!("libdeflate rejected level {level}: {e:?}"))
}

/// The deflate framing a writer wraps its stream in.
#[derive(Clone, Copy)]
pub enum Framing {
    Gzip,
    Zlib,
}

/// `data` deflated by libdeflate at `lvl` in one call, framed as `framing`.
pub fn deflate(lvl: CompressionLvl, data: &[u8], framing: Framing) -> Result<Vec<u8>, String> {
    let mut c = Compressor::new(lvl);
    let bound = match framing {
        Framing::Gzip => c.gzip_compress_bound(data.len()),
        Framing::Zlib => c.zlib_compress_bound(data.len()),
    };
    let mut out = vec![0u8; bound];
    let n = match framing {
        Framing::Gzip => c.gzip_compress(data, &mut out),
        Framing::Zlib => c.zlib_compress(data, &mut out),
    }
    .map_err(|e| format!("deflate failed: {e}"))?;
    out.truncate(n);
    Ok(out)
}

fn member(lvl: CompressionLvl, data: &[u8]) -> Result<Vec<u8>, String> {
    deflate(lvl, data, Framing::Gzip)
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
    check_threads(threads)?;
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
        check_threads(threads)?;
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

#[cfg(test)]
#[path = "gzip_writer_tests.rs"]
mod tests;
