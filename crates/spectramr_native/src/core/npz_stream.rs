//! One deflated `.npz` member decoded as a forward stream into the caller's buffer. Deflate has
//! no random access, so `Stream` decodes from the member's first byte and skips forward to each
//! read. A read before the decoder's position restarts it, which only a caller that breaks the
//! order does; `read_runs` sorts a negative-step selection's runs, so the reader never restarts.
//! The input is a bounded span of the file, never more than the member's packed length, and the
//! output never passes the declared size.
//!
//! Peak memory, for one selection: the caller's output + the decoder's window and tables (about
//! 45 KiB, flate2's rust backend) + an 8 KiB skip scratch + 24 bytes per run of an out-of-order
//! selection (`npy_read.rs`). No term grows with the member; the member is never inflated whole.
//!
//! Corrupt input: a stream that ends before the declared size, or has more output, raises. The
//! tail is checked only when a read reaches the member's end; a selection that stops earlier does
//! not verify it. The zip CRC is not checked (`np.load` checks it).

use super::error::{Error, Result};
use flate2::read::DeflateDecoder;
use std::fs::File;
use std::io::{self, Read};
use std::os::unix::fs::FileExt;

/// The packed bytes `[pos, end)` of the file, read with `pread` so the decoder owns its position.
struct Span {
    file: File,
    pos: u64,
    end: u64,
}

impl Read for Span {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let want = buf.len().min((self.end - self.pos) as usize);
        if want == 0 {
            return Ok(0);
        }
        let n = self.file.read_at(&mut buf[..want], self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

pub struct Stream {
    file: File,
    start: u64,
    packed: u64,
    size: u64,
    dec: DeflateDecoder<Span>,
    /// Decoded bytes consumed so far.
    at: u64,
}

fn io_err(e: io::Error, key: &str) -> Error {
    match e.kind() {
        io::ErrorKind::UnexpectedEof => Error::Value(format!(
            "corrupt .npz (zip): member {key:?} ends before its declared size"
        )),
        _ => Error::Value(format!(
            "corrupt .npz (zip): member {key:?} does not inflate: {e}"
        )),
    }
}

impl Stream {
    /// The member whose `packed` deflate bytes start at `start` and which inflates to `size`.
    pub fn new(file: File, start: u64, packed: u64, size: u64) -> Result<Self> {
        let dec = DeflateDecoder::new(Span {
            file: file.try_clone()?,
            pos: start,
            end: start.saturating_add(packed),
        });
        Ok(Stream {
            file,
            start,
            packed,
            size,
            dec,
            at: 0,
        })
    }

    fn restart(&mut self) -> Result<()> {
        self.dec = DeflateDecoder::new(Span {
            file: self.file.try_clone()?,
            pos: self.start,
            end: self.start.saturating_add(self.packed),
        });
        self.at = 0;
        Ok(())
    }

    /// The `.npy` header at the member's start, read forward: `end_of` gives its length from the
    /// first 12 bytes, and the bytes past them are read after, so the stream never restarts.
    pub fn head(
        &mut self,
        have: u64,
        key: &str,
        end_of: impl Fn(&[u8]) -> Result<usize>,
    ) -> Result<Vec<u8>> {
        let n = have.min(12) as usize;
        let mut head = vec![0u8; n];
        self.read_exact_at(0, &mut head, key)?;
        let end = end_of(&head)?;
        if end as u64 > have {
            return Err(Error::Value(
                "truncated: the npy header runs past the member".into(),
            ));
        }
        if end > n {
            head.resize(end, 0);
            self.read_exact_at(n as u64, &mut head[n..], key)?;
        } else {
            head.truncate(end);
        }
        Ok(head)
    }

    /// Fill `buf` with the member's bytes `[pos, pos + buf.len())`, in place of a whole inflate.
    pub fn read_exact_at(&mut self, pos: u64, buf: &mut [u8], key: &str) -> Result<()> {
        let end = pos
            .checked_add(buf.len() as u64)
            .filter(|&e| e <= self.size)
            .ok_or_else(|| Error::Value(format!("member {key:?} read past its declared size")))?;
        if pos < self.at {
            self.restart()?;
        }
        let skip = pos - self.at;
        if skip > 0 {
            let got = io::copy(&mut (&mut self.dec).take(skip), &mut io::sink())
                .map_err(|e| io_err(e, key))?;
            if got != skip {
                return Err(io_err(io::ErrorKind::UnexpectedEof.into(), key));
            }
        }
        self.dec.read_exact(buf).map_err(|e| io_err(e, key))?;
        self.at = end;
        if end == self.size {
            self.finish(key)?;
        }
        Ok(())
    }

    /// Read `runs` (`(member byte, output byte, length)`) into `out` in member order, sorting
    /// them in place: one forward pass, never a restart per run.
    pub fn read_runs(
        &mut self,
        runs: &mut [(u64, usize, usize)],
        out: &mut [u8],
        key: &str,
    ) -> Result<()> {
        runs.sort_unstable();
        for &(at, o, n) in runs.iter() {
            self.read_exact_at(at, &mut out[o..o + n], key)?;
        }
        Ok(())
    }

    /// Decode the member's remaining bytes and verify the tail: the declared size is met exactly
    /// and nothing follows. A selection that ends at the array's last byte calls this, so a
    /// member whose declared size is larger than its stream is refused.
    pub fn finish(&mut self, key: &str) -> Result<()> {
        let mut left = self.size - self.at;
        let mut scratch = [0u8; 4096];
        while left > 0 {
            let n = left.min(scratch.len() as u64) as usize;
            self.dec
                .read_exact(&mut scratch[..n])
                .map_err(|e| io_err(e, key))?;
            left -= n as u64;
        }
        self.at = self.size;
        let mut probe = [0u8; 1];
        if self.dec.read(&mut probe).map_err(|e| io_err(e, key))? != 0 {
            return Err(Error::Value(format!(
                "corrupt .npz (zip): member {key:?} inflates past its declared size"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "npz_stream_tests.rs"]
mod tests;
