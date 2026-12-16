//! NIfTI voxel decoding: locate the selected bytes (seek for `.nii`, a forward inflate that stops
//! at the selection's end for `.nii.gz`), then
//! byte-swap or scale them into the caller's buffer. With the reader cache on (by default for a
//! slice read), a `.nii.gz` whose header-declared stream fits the budget is inflated whole once
//! and served from the cache.
//! Peak memory: the output, plus the selection's raw bytes when it is scaled, plus one inflated
//! stream (at most the cache budget) while a cached file is filled; nothing else grows with the
//! file. Scaling is `f32(f64(x) * slope + inter)`,
//! two separately rounded f64 operations (never `mul_add`), as `volumes/encodings.py::decode`.
//!
//! No rayon here: the reader runs inside forked DataLoader workers, and a child forked after the
//! parent touched the rayon pool inherits a pool without threads, so `par_iter` would hang.
//! The conversion loops are `multiversion` SIMD and sequential; inflate is sequential anyway.

use super::body::Span;
use super::convert::{scale_into, swap_in_place};
use super::dtype::cast_mut;
use super::limits::{inflate_bound, try_zeroed};
use super::nifti::{DType, Error, Header, Result, fmt_err, header_len, parse_header};
use super::nifti_complex::scale_complex_into;
use super::nifti_ext;
use super::nifti_gzip::{Stream, inflate_exact};
pub use super::nifti_gzip::{inflate_into, isize_hint};
use super::nifti_gzip_index as gz_index;
use super::read_cache::{self, Block, BlockKey, FileId};
pub use super::volume_select::Select;
use super::volume_select::{element_count, select};
use std::cell::RefCell;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub(super) enum Source {
    File(File),
    /// The compressed file; `fill` inflates forward to the selection and stops at its end.
    Gz(File),
    /// The caller holds the inflated stream and decodes with `fill_from`.
    Caller,
    /// The inflated stream up to the header-declared end, shared with the reader cache.
    Shared(Block),
}

pub struct Opened {
    pub header: Header,
    pub scaling: Option<(f64, f64)>,
    pub out_shape: Vec<usize>,
    pub n_elems: usize,
    /// `(ecode, esize)` of each header extension, contents unread.
    pub extensions: Vec<(i64, i64)>,
    byte_start: usize,
    /// `n_elems` stored elements in bytes; `byte_start + byte_len` fits in `usize`.
    byte_len: usize,
    /// The selection ends on the volume's last element (a whole volume or its last slice).
    ends_volume: bool,
    pub(super) source: Source,
}

impl Opened {
    /// Scaled real data is float32, scaled complex is complex128 (nibabel's dtype), else stored.
    pub fn out_dtype(&self) -> DType {
        match (self.scaling, self.header.dtype.is_complex()) {
            (None, _) => self.header.dtype,
            (Some(_), true) => DType::C128,
            (Some(_), false) => DType::F32,
        }
    }
    /// One past the selection's last stored byte.
    fn byte_end(&self) -> usize {
        self.byte_start + self.byte_len
    }
}

fn overflow<T>(h: &Header) -> Result<T> {
    fmt_err(format!(
        "vox_offset {} with shape {:?} of {} overflows the address space",
        h.vox_offset,
        h.dims,
        h.dtype.name()
    ))
}

fn plan(header: Header, sel: Select, source: Source) -> Result<Opened> {
    let scaling = header.scaling()?;
    let (start, n_elems, out_shape) = select(&header.dims, sel)?;
    let ends_volume = start + n_elems == element_count(&header.dims)?;
    let size = header.dtype.size();
    let offset = usize::try_from(header.vox_offset).ok();
    let byte_start = offset.and_then(|o| start.checked_mul(size)?.checked_add(o));
    let byte_len = n_elems.checked_mul(size);
    let (Some(byte_start), Some(byte_len)) = (byte_start, byte_len) else {
        return overflow(&header);
    };
    if byte_start.checked_add(byte_len).is_none() {
        return overflow(&header);
    }
    Ok(Opened {
        header,
        scaling,
        out_shape,
        n_elems,
        extensions: Vec::new(),
        byte_start,
        byte_len,
        ends_volume,
        source,
    })
}

/// An opened file, told apart by the gzip magic. With the reader cache on, a gzip file whose
/// inflated stream fits the budget is that stream, cached under the file's identity, so a hit
/// reads no compressed byte; a larger one is read forward like an uncached file. With no budget
/// configured, only a slice read (`sel` other than `All`) caches the stream, under the default.
pub enum Input {
    Gz(File),
    File(File),
    Inflated(Block),
}

pub fn read_input(path: &Path, sel: Select) -> Result<Input> {
    let file = File::open(path)?;
    let mut head = [0u8; 2];
    if file.read_at(&mut head, 0)? != 2 || head != [0x1f, 0x8b] {
        return Ok(Input::File(file));
    }
    let configured = read_cache::configured();
    if !configured && sel == Select::All {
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

/// Raise unless the selection lies inside the `have` bytes of the file or inflated stream.
fn check_extent(p: &Opened, have: u64, what: &str) -> Result<()> {
    let off = p.header.vox_offset;
    if off > have || (off == have && p.byte_len > 0) {
        return fmt_err(format!(
            "vox_offset {off} is at or beyond the end of the {what} ({have} bytes)"
        ));
    }
    let need = p.byte_end();
    if have < need as u64 {
        return fmt_err(format!(
            "truncated: data needs {need} bytes, {what} has {have}"
        ));
    }
    Ok(())
}

/// The plan for an inflated stream (header at byte 0); the caller keeps the bytes.
pub fn plan_stream(stream: &[u8], sel: Select) -> Result<Opened> {
    let len = header_len(stream).filter(|&l| stream.len() >= l);
    let len = len.ok_or_else(|| Error::Value("stream ends inside the NIfTI header".into()))?;
    let mut p = plan(parse_header(&stream[..len])?, sel, Source::Caller)?;
    check_extent(&p, stream.len() as u64, "inflated stream")?;
    p.extensions = nifti_ext::extensions_of(&p.header, stream.len() as u64, |at, n| {
        let s = usize::try_from(at).unwrap_or(usize::MAX);
        stream
            .get(s..s.saturating_add(n))
            .map(<[u8]>::to_vec)
            .ok_or_else(|| Error::Value("stream ends inside a header extension".into()))
    })?;
    Ok(p)
}

/// The plan read from the first inflated bytes of `gz`: only the header is inflated.
fn plan_gz(gz: &File, sel: Select) -> Result<Opened> {
    let mut head = [0u8; 540];
    let got = Stream::of_file(gz).read_up_to(&mut head)?;
    let len = header_len(&head[..got]).filter(|&l| got >= l);
    let len = len.ok_or_else(|| Error::Value("stream ends inside the NIfTI header".into()))?;
    let p = plan(parse_header(&head[..len])?, sel, Source::Caller)?;
    // Refuse before the caller sizes an output from header fields the file cannot back.
    check_extent(
        &p,
        inflate_bound(gz.metadata()?.len()).max(got as u64),
        "largest stream this file can inflate to",
    )?;
    Ok(p)
}

/// The header extensions of a `.nii.gz`, walked forward through the inflated stream: only the
/// flag and the record words are read, the contents are skipped.
pub(super) fn gz_extensions(gz: &File, h: &Header) -> Result<Vec<(i64, i64)>> {
    let s = RefCell::new(Stream::of_file(gz));
    let have = inflate_bound(gz.metadata()?.len());
    nifti_ext::extensions_of(h, have, |at, n| {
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

/// One past the last inflated byte a `.nii.gz` read of `sel` needs, from the header alone.
pub fn gz_end(gz: &File, sel: Select) -> Result<usize> {
    Ok(plan_gz(gz, sel)?.byte_end())
}

/// Parse the header and position on the selection. Nothing beyond a gzip header is inflated
/// here; `fill` inflates forward and stops at the selection's end.
pub fn open(input: Input, sel: Select) -> Result<Opened> {
    let file = match input {
        Input::File(f) => f,
        Input::Inflated(block) => {
            let mut p = plan_stream(&block, sel)?;
            p.source = Source::Shared(block);
            return Ok(p);
        }
        Input::Gz(gz) => {
            let mut p = plan_gz(&gz, sel)?;
            p.extensions = gz_extensions(&gz, &p.header)?;
            p.source = Source::Gz(gz);
            return Ok(p);
        }
    };
    let mut hdr = vec![0u8; 544];
    let got = read_up_to(&file, &mut hdr)?;
    let mut p = plan(parse_header(&hdr[..got])?, sel, Source::File(file))?;
    let Source::File(f) = &p.source else {
        unreachable!()
    };
    let have = f.metadata()?.len();
    check_extent(&p, have, "file")?;
    p.extensions = file_extensions(f, &hdr[..got], &p.header, have)?;
    Ok(p)
}

/// The header extensions of an uncompressed file whose first bytes `head` are already read.
pub(super) fn file_extensions(
    f: &File,
    head: &[u8],
    h: &Header,
    have: u64,
) -> Result<Vec<(i64, i64)>> {
    // The flag and the first records usually sit inside the header bytes already read.
    nifti_ext::extensions_of(h, have, |at, n| {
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

impl Opened {
    pub fn byte_range(&self) -> std::ops::Range<usize> {
        self.byte_start..self.byte_end()
    }

    /// Whether the stored byte order differs from this machine's.
    pub fn swap_needed(&self) -> bool {
        self.header.big_endian == cfg!(target_endian = "little") && self.header.dtype.size() > 1
    }

    /// Write the selection into `out`: `byte_len` bytes of the stored dtype when unscaled, else
    /// `n_elems` float32 values (as bytes). The caller has checked dtype and length.
    pub fn fill(self, out: &mut [u8]) -> Result<()> {
        let range = self.byte_range();
        match &self.source {
            Source::Caller => fmt_err("this plan has no source; decode it with fill_from"),
            Source::Shared(m) => self.fill_from(m, out),
            Source::Gz(gz) if self.scaling.is_none() => {
                self.inflate_selection(gz, &mut out[..range.len()])?;
                if self.swap_needed() {
                    swap_in_place(&mut out[..range.len()], self.header.dtype.swap_unit());
                }
                Ok(())
            }
            Source::Gz(gz) => {
                let mut raw = vec![0u8; range.len()];
                self.inflate_selection(gz, &mut raw)?;
                self.decode(&raw, out)
            }
            Source::File(f) if self.scaling.is_none() => {
                f.read_exact_at(&mut out[..range.len()], range.start as u64)?;
                if self.swap_needed() {
                    swap_in_place(&mut out[..range.len()], self.header.dtype.swap_unit());
                }
                Ok(())
            }
            Source::File(f) => {
                let mut raw = vec![0u8; range.len()];
                f.read_exact_at(&mut raw, range.start as u64)?;
                self.decode(&raw, out)
            }
        }
    }

    /// The selection's stored bytes into `raw`: skip to its start, read it, stop. Peak memory
    /// is the inflater's window, whatever the volume or the stream holds beyond the selection.
    fn inflate_selection(&self, gz: &File, raw: &mut [u8]) -> Result<()> {
        let whole = self.ends_volume && self.byte_start as u64 == self.header.vox_offset;
        if let Some(got) = gz_index::read_part(gz, whole, self.byte_start as u64, raw)? {
            return check_extent(self, (self.byte_start + got) as u64, "inflated stream");
        }
        let mut s = Stream::of_file(gz);
        if s.skip(self.byte_start)? == self.byte_start {
            s.read_up_to(raw)?;
        }
        check_extent(self, s.pos as u64, "inflated stream")?;
        // A read to the volume's end checks every CRC left in the stream; others stop early.
        match self.ends_volume {
            true => s.verify_to_end(),
            false => s.verify_if_ended(),
        }
    }

    /// [`Opened::fill`] from an inflated stream that starts at the header.
    pub fn fill_from(&self, stream: &[u8], out: &mut [u8]) -> Result<()> {
        let src = &stream[self.byte_range()];
        if self.scaling.is_none() {
            out[..src.len()].copy_from_slice(src);
            if self.swap_needed() {
                swap_in_place(&mut out[..src.len()], self.header.dtype.swap_unit());
            }
            return Ok(());
        }
        self.decode(src, out)
    }

    fn decode(&self, src: &[u8], out: &mut [u8]) -> Result<()> {
        let (slope, inter) = self.scaling.expect("decode is the scaled path");
        let swap = self.header.big_endian == cfg!(target_endian = "little");
        if self.header.dtype.is_complex() {
            let dst = cast_mut::<[f64; 2]>(out, self.n_elems)?;
            return scale_complex_into(self.header.dtype, src, swap, slope, inter, dst);
        }
        let dst = cast_mut::<f32>(out, self.n_elems)?;
        scale_into(self.header.dtype, src, swap, slope, inter, dst);
        Ok(())
    }
}
