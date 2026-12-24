//! The inputs of a NIfTI read: the file or its cached inflated stream, the gzip sizing helpers
//! (`gz_isize`, `read_all`) and the header-extension walks. Split from `nifti_data.rs`.

use super::body::Span;
use super::limits::{inflate_bound, try_zeroed};
use super::nifti::{Error, Header, Result, fmt_err};
use super::nifti_data::gz_end;
use super::nifti_ext;
use super::nifti_gzip::{Stream, inflate_exact, inflate_into, isize_hint};
use super::read_cache::{self, Block, BlockKey, FileId};
use super::staged;
use super::volume_gather::Pick;
use super::volume_select::Select;
use std::cell::RefCell;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// An opened file, told apart by the gzip magic. With the reader cache on, a gzip file whose
/// inflated stream fits the budget is that stream, cached under the file's identity, so a hit
/// reads no compressed byte; a larger one is read forward like an uncached file. With no budget
/// configured, only a selection read (`sel` other than the whole array) caches the stream, under the default.
pub enum Input {
    Gz(File),
    File(File),
    Inflated(Block),
}

/// Whether `f` starts with the gzip magic.
pub(super) fn is_gzip(f: &File) -> Result<bool> {
    let mut magic = [0u8; 2];
    Ok(f.read_at(&mut magic, 0)? == 2 && magic == [0x1f, 0x8b])
}

pub fn read_input(path: &Path, sel: impl Into<Pick>) -> Result<Input> {
    let sel = sel.into();
    let file = staged::open(path)?;
    if !is_gzip(&file)? {
        return Ok(Input::File(file));
    }
    let configured = read_cache::configured();
    if !configured && sel.is_all() {
        // A whole volume read with no budget set is usually read once: streamed, as before.
        return Ok(Input::Gz(file));
    }
    let id = FileId::of(&file)?;
    let key = BlockKey::Inflated(id);
    let budget = read_cache::budget_for(&key);
    if budget > 0 {
        read_cache::note_path(path, id);
        let fp = || read_cache::fingerprint(&file, 0, id.size);
        if let Some(block) = read_cache::lookup(&key, &fp) {
            return Ok(Input::Inflated(block));
        }
        // A stream the budget cannot hold would be inflated whole on every read and dropped.
        let end = gz_end(&file, Select::All)?;
        if end as u64 <= budget {
            match read_cache::decoded(key, &fp, || inflate_all(&file, end)) {
                Ok(block) => return Ok(Input::Inflated(block)),
                // By default a stream that fails whole is read as uncached, which raises or not.
                Err(_) if !configured => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(Input::Gz(file))
}

/// The inflated stream up to `end` (the header-declared end), its last member verified.
fn inflate_all(gz: &File, end: usize) -> Result<Vec<u8>> {
    if let Some(out) = inflate_exact(gz, end)? {
        return Ok(out);
    }
    let mut out = try_zeroed(end, "the inflated stream")?;
    // One member whose ISIZE is the declared end: libdeflate in one shot, as the uncached
    // whole-volume read does; the streaming inflate below was 1.5x slower on a cold fill.
    if gz_isize(gz)? == end && inflate_into(&read_all(gz)?, &mut out)? == Some(end) {
        return Ok(out);
    }
    let mut s = Stream::of_file(gz);
    let got = s.read_up_to(&mut out)?;
    if got < end {
        // A short stream keeps its `end` bytes of capacity, which the cache does not count.
        out.truncate(got);
        out.shrink_to_fit();
    }
    s.verify_to_end()?;
    Ok(out)
}

/// The whole compressed file, for the one-shot whole-volume inflate.
pub fn read_all(file: &File) -> Result<Vec<u8>> {
    // Sized once from the file length: a growing `Vec` would peak at up to twice the file.
    let len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
    let mut gz = Vec::new();
    if gz.try_reserve_exact(len).is_err() {
        return fmt_err(format!(
            "cannot allocate {len} bytes for the compressed file"
        ));
    }
    Span::new(file, 0, u64::MAX).read_to_end(&mut gz)?;
    Ok(gz)
}

/// The header extensions of a `.nii.gz`, walked forward through the inflated stream: only the
/// flag and the record words are read, the contents are skipped.
pub(super) fn gz_extensions(gz: &File, h: &Header) -> Result<Vec<(i64, i64)>> {
    let s = RefCell::new(Stream::of_file(gz));
    let have = inflate_bound(gz.metadata()?.len());
    nifti_ext::extensions_of(h, h.vox_offset, have, |at, n| {
        let mut s = s.borrow_mut();
        let pos = s.pos as u64;
        let short = || Error::Value("stream ends inside a header extension".into());
        let skip = usize::try_from(at.checked_sub(pos).ok_or_else(short)?).map_err(|_| short())?;
        if s.skip(skip)? != skip {
            return Err(short());
        }
        let mut b = vec![0u8; n];
        if s.read_up_to(&mut b)? != n {
            return Err(short());
        }
        Ok(b)
    })
}

/// ISIZE of the file's last four bytes (the last member's length mod 2^32); 0 for a shorter file.
pub fn gz_isize(gz: &File) -> Result<usize> {
    let len = gz.metadata()?.len();
    let mut tail = [0u8; 4];
    if len < 4 {
        return Ok(0);
    }
    gz.read_exact_at(&mut tail, len - 4)?;
    Ok(isize_hint(&tail))
}

/// The header extensions of an uncompressed file whose first bytes `head` are already read.
pub(super) fn file_extensions(
    f: &File,
    head: &[u8],
    h: &Header,
    have: u64,
) -> Result<Vec<(i64, i64)>> {
    // The flag and the first records usually sit inside the header bytes already read.
    nifti_ext::extensions_of(h, h.vox_offset, have, |at, n| {
        let s = usize::try_from(at).unwrap_or(usize::MAX);
        if let Some(b) = head.get(s..s.saturating_add(n)) {
            return Ok(b.to_vec());
        }
        let mut b = vec![0u8; n];
        f.read_exact_at(&mut b, at)?;
        Ok(b)
    })
}

pub(super) fn read_up_to(f: &File, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        match f.read_at(&mut buf[got..], got as u64)? {
            0 => break,
            n => got += n,
        }
    }
    Ok(got)
}
