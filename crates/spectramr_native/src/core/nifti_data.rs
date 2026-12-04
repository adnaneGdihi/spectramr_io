//! NIfTI voxel decoding: locate the selected bytes (seek for `.nii`, inflate for `.nii.gz`), then
//! byte-swap or scale them into the caller's buffer. Scaling is `f32(f64(x) * slope + inter)`,
//! two separately rounded f64 operations (never `mul_add`), as `volumes/encodings.py::decode`.
//!
//! No rayon here: the reader runs inside forked DataLoader workers, and a child forked after the
//! parent touched the rayon pool inherits a pool without threads, so `par_iter` would hang.
//! The conversion loops are `multiversion` SIMD and sequential; inflate is sequential anyway.

use super::convert::{scale_into, swap_in_place};
use super::nifti::{DType, Error, Header, Result, fmt_err, header_len, parse_header};
use super::nifti_complex::scale_complex_into;
use super::nifti_ext;
use super::nifti_gzip::inflate;
pub use super::nifti_gzip::{inflate_into, isize_hint};
use super::read_cache::{self, Block, BlockKey, FileId};
use super::reader::cast_mut;
pub use super::volume_select::Select;
use super::volume_select::select;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

enum Source {
    File(File),
    /// The inflated stream from byte 0 (header included), at least up to the selection's end.
    Memory(Vec<u8>),
    /// The whole inflated stream, shared with the reader cache.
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
    source: Source,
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
        source,
    })
}

/// A file as read from disk: the whole compressed stream for gzip (by magic), else the handle.
/// With the reader cache on, gzip is the whole inflated stream, cached under the file's identity,
/// so a hit reads no compressed byte.
pub enum Input {
    Gz(Vec<u8>),
    File(File),
    Inflated(Block),
}

pub fn read_input(path: &Path) -> Result<Input> {
    let mut file = File::open(path)?;
    let mut head = [0u8; 2];
    if file.read_at(&mut head, 0)? != 2 || head != [0x1f, 0x8b] {
        return Ok(Input::File(file));
    }
    if read_cache::enabled() {
        let id = FileId::of(&file)?;
        read_cache::note_path(path, id);
        let block = read_cache::decoded(BlockKey::Inflated(id), || {
            let mut gz = Vec::new();
            file.read_to_end(&mut gz)?;
            inflate(&gz, |_| Ok(None))
        })?;
        return Ok(Input::Inflated(block));
    }
    let mut gz = Vec::new();
    file.read_to_end(&mut gz)?;
    Ok(Input::Gz(gz))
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
    let mut p = plan(
        parse_header(&stream[..len])?,
        sel,
        Source::Memory(Vec::new()),
    )?;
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

/// Parse the header and position on the selection; gzip is inflated up to the selection's end.
pub fn open(input: Input, sel: Select) -> Result<Opened> {
    let file = match input {
        Input::File(f) => f,
        Input::Inflated(block) => {
            let mut p = plan_stream(&block, sel)?;
            p.source = Source::Shared(block);
            return Ok(p);
        }
        Input::Gz(gz) => {
            let mut end = None;
            let buf = inflate(&gz, |b| {
                let Some(len) = header_len(b).filter(|&l| b.len() >= l) else {
                    return Ok(None);
                };
                let p = plan(parse_header(&b[..len])?, sel, Source::Memory(Vec::new()))?;
                end = Some(p.byte_end());
                Ok(end)
            })?;
            let mut p = plan_stream(&buf, sel)?;
            p.source = Source::Memory(buf);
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
    let head = &hdr[..got];
    // The flag and the first records usually sit inside the header bytes already read.
    p.extensions = nifti_ext::extensions_of(&p.header, have, |at, n| {
        let s = usize::try_from(at).unwrap_or(usize::MAX);
        if let Some(b) = head.get(s..s.saturating_add(n)) {
            return Ok(b.to_vec());
        }
        let mut b = vec![0u8; n];
        f.read_exact_at(&mut b, at)?;
        Ok(b)
    })?;
    Ok(p)
}

fn read_up_to(f: &File, buf: &mut [u8]) -> std::io::Result<usize> {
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
            Source::Memory(m) => self.fill_from(m, out),
            Source::Shared(m) => self.fill_from(m, out),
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
