//! gzip inflate for the NIfTI reader. [`Stream`] reads forward and stops where the selection
//! ends; [`inflate_into`] is the one-shot libdeflate path for a whole volume whose size is known,
//! through the `_ex` API so concatenated members (the native gzip writer's multi-thread output)
//! are read in full.

use super::body::Span;
use super::nifti::{Result, fmt_err};
use flate2::bufread::GzDecoder;
use libdeflate_sys as sys;
use std::fs::File;
use std::io::{BufRead, BufReader, ErrorKind, Read};

struct Inflater(*mut sys::libdeflate_decompressor);
impl Drop for Inflater {
    fn drop(&mut self) {
        // SAFETY: `self.0` came from `libdeflate_alloc_decompressor`, is non-null (checked at
        // construction) and is freed exactly once, here.
        unsafe { sys::libdeflate_free_decompressor(self.0) }
    }
}

/// The inflated stream of concatenated gzip members, read forward. Time and memory follow the
/// bytes asked for, so a slice near the start of a volume does not pay for the volume, and a
/// file cannot make the reader hold more than the header declares. A member's CRC is checked
/// when a read reaches its end ([`Stream::verify_if_ended`]); a read that stops inside a member
/// does not reach it.
pub struct Stream<R: Read> {
    inner: Members<R>,
    /// Inflated bytes consumed so far.
    pub pos: usize,
}

/// The members one after another. Zero bytes after the last member are padding (tar and some
/// writers add them); any other byte there raises.
struct Members<R: Read> {
    /// `None` once the last member and its padding are consumed.
    member: Option<GzDecoder<BufReader<R>>>,
}

/// Position `r` on the next member; `false` at the end of the input or of its zero padding.
fn next_member(r: &mut impl BufRead) -> std::io::Result<bool> {
    let mut padded = false;
    loop {
        let buf = match r.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        match buf.iter().position(|&b| b != 0) {
            None if buf.is_empty() => return Ok(false),
            None => {
                let n = buf.len();
                r.consume(n);
                padded = true;
            }
            Some(0) if !padded => return Ok(true),
            Some(_) => {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "bytes other than zero padding after a gzip member",
                ));
            }
        }
    }
}

impl<R: Read> Read for Members<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            let Some(m) = self.member.as_mut() else {
                return Ok(0);
            };
            match m.read(out) {
                Ok(0) => {}
                other => return other,
            }
            // The member ended and flate2 has checked its CRC and length.
            let mut rest = self.member.take().expect("checked above").into_inner();
            if next_member(&mut rest)? {
                self.member = Some(GzDecoder::new(rest));
            }
        }
    }
}

impl<'a> Stream<Span<&'a File>> {
    /// The compressed bytes are read as the inflater asks for them, 256 KiB at a time.
    pub fn of_file(file: &'a File) -> Self {
        Self::new(Span::new(file, 0, u64::MAX))
    }
}

impl<R: Read> Stream<R> {
    pub fn new(gz: R) -> Self {
        Self {
            inner: Members {
                member: Some(GzDecoder::new(BufReader::with_capacity(256 << 10, gz))),
            },
            pos: 0,
        }
    }

    /// Fill `out` from the stream; a short count means the stream ended.
    pub fn read_up_to(&mut self, out: &mut [u8]) -> Result<usize> {
        let mut got = 0;
        while got < out.len() {
            match self.inner.read(&mut out[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return corrupt(self.pos + got, &e),
            }
        }
        self.pos += got;
        Ok(got)
    }

    /// When the bytes read so far end a member, check that member's CRC and what follows it.
    /// flate2 verifies a member only on the read after its last byte, so a read that stops
    /// exactly there has not verified it yet. Costs at most one inflated byte.
    pub fn verify_if_ended(&mut self) -> Result<()> {
        let mut probe = [0u8; 1];
        loop {
            match self.inner.read(&mut probe) {
                // One more byte exists (not consumed from `pos`'s point of view) or the stream
                // ended cleanly: either way every member that ended has been checked.
                Ok(_) => return Ok(()),
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return corrupt(self.pos, &e),
            }
        }
    }

    /// Inflate whatever is left (bytes past the declared volume, which a corrupt stream can
    /// produce) to the end of the last member, so every member's CRC and length are checked.
    pub fn verify_to_end(&mut self) -> Result<()> {
        let mut scratch = [0u8; 64 << 10];
        loop {
            match self.inner.read(&mut scratch) {
                Ok(0) => return Ok(()),
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return corrupt(self.pos, &e),
            }
        }
    }

    /// Discard `n` bytes; a short count means the stream ended.
    pub fn skip(&mut self, n: usize) -> Result<usize> {
        let at = self.pos;
        let got = std::io::copy(&mut (&mut self.inner).take(n as u64), &mut std::io::sink())
            .or_else(|e| corrupt(at, &e))? as usize;
        self.pos += got;
        Ok(got)
    }
}

fn corrupt<T>(at: usize, e: &std::io::Error) -> Result<T> {
    fmt_err(format!("corrupt gzip stream near inflated byte {at}: {e}"))
}

/// ISIZE of the last gzip member: the inflated size of a single-member stream below 4 GiB.
pub fn isize_hint(gz: &[u8]) -> usize {
    let at = gz.len().saturating_sub(4);
    gz.get(at..).map_or(0, |b| {
        u32::from_le_bytes(b.try_into().unwrap_or([0; 4])) as usize
    })
}

/// Inflate every member into `out`; `Ok(None)` when they do not fit (multi-member stream or a
/// wrong ISIZE), so the caller can fall back to [`inflate`]. Returns the bytes written.
pub fn inflate_into(gz: &[u8], out: &mut [u8]) -> Result<Option<usize>> {
    // SAFETY: allocation has no preconditions; a null result is checked before any use.
    let d = Inflater(unsafe { sys::libdeflate_alloc_decompressor() });
    if d.0.is_null() {
        return fmt_err("libdeflate could not allocate a decompressor");
    }
    let (mut inp, mut pos) = (0usize, 0usize);
    while inp < gz.len() && !gz[inp..].iter().all(|&b| b == 0) {
        let (mut used, mut wrote) = (0usize, 0usize);
        // SAFETY: libdeflate reads `gz[inp..]` and writes at most `out.len() - pos` bytes.
        let r = unsafe {
            sys::libdeflate_gzip_decompress_ex(
                d.0,
                gz[inp..].as_ptr().cast(),
                gz.len() - inp,
                out[pos..].as_mut_ptr().cast(),
                out.len() - pos,
                &mut used,
                &mut wrote,
            )
        };
        match r {
            sys::libdeflate_result_LIBDEFLATE_SUCCESS => (inp, pos) = (inp + used, pos + wrote),
            sys::libdeflate_result_LIBDEFLATE_INSUFFICIENT_SPACE => return Ok(None),
            _ => return fmt_err(format!("corrupt gzip member at compressed byte {inp}")),
        }
    }
    Ok(Some(pos))
}

/// The stream inflated in one libdeflate call (about twice the streaming inflater's speed) when
/// it is exactly `end` bytes: every member's CRC and length are checked and the bytes are the
/// streaming inflater's. Anything else (a longer or shorter stream, a corrupt member, garbage after
/// the last one) is `None`, and the streaming path decides, raising as before. A last member whose
/// ISIZE alone exceeds `end` is declined before inflating. Peak memory adds the compressed file.
pub fn inflate_exact(gz: &File, end: usize) -> Result<Option<Vec<u8>>> {
    if end < 1 << 32 && super::nifti_data::gz_isize(gz)? > end {
        return Ok(None);
    }
    let comp = super::nifti_data::read_all(gz)?;
    let mut out = super::limits::try_zeroed(end, "the inflated stream")?;
    Ok(match inflate_into(&comp, &mut out) {
        Ok(Some(n)) if n == end => Some(out),
        _ => None,
    })
}

#[cfg(test)]
#[path = "nifti_gzip_tests.rs"]
mod tests;
