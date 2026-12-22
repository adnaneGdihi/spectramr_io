//! NIfTI voxel decoding: locate the selected bytes (seek for `.nii`, a forward inflate that stops
//! at the selection's end for `.nii.gz`), then byte-swap, gather or scale them into the caller's
//! buffer (`nifti_fill.rs`). With the reader cache on (by default for a selection read), a
//! `.nii.gz` whose header-declared stream fits the budget is inflated whole once and served from
//! the cache. A gathered selection of a raw file reads only its runs.
//! Peak memory: the output, plus the selection's raw bytes when the read is scaled or converted,
//! plus the covering bytes when a stream is gathered, plus one inflated stream (at most the cache
//! budget) while a cached file is filled; nothing else grows with the file. Scaling is
//! `f32(f64(x) * slope + inter)`,
//! two separately rounded f64 operations (never `mul_add`), as `volumes/encodings.py::decode`;
//! `dtype="float32"`/`"float64"` follow nibabel's `get_fdata` instead (`nifti_float.rs`).
//!
//! No rayon here: the reader runs inside forked DataLoader workers, and a child forked after the
//! parent touched the rayon pool inherits a pool without threads, so `par_iter` would hang.
//! The conversion loops are `multiversion` SIMD and sequential; inflate is sequential anyway.

use super::limits::inflate_bound;
use super::nifti::{DType, Error, Header, Result, fmt_err, header_len, parse_header};
use super::nifti_ext;
pub use super::nifti_float::Want;
use super::nifti_gzip::Stream;
pub use super::nifti_gzip::{inflate_into, isize_hint};
pub use super::nifti_input::{Input, gz_isize, read_all, read_input};
pub(super) use super::nifti_input::{file_extensions, gz_extensions, read_up_to};
use super::nifti_pair;
use super::read_cache::Block;
use super::volume_gather::{Gather, Pick, pick};
pub use super::volume_select::Select;
use super::volume_select::element_count;
use std::fs::File;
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
    /// Stored bytes of the range read from the file: the selection, or what covers a gather.
    pub(super) byte_start: usize,
    /// The range's length; `byte_start + byte_len` fits in `usize`.
    pub(super) byte_len: usize,
    /// The range ends on the volume's last element (a whole volume or its last slice).
    pub(super) ends_volume: bool,
    pub(super) source: Source,
    pub(super) gather: Option<Gather>,
    pub(super) want: Want,
}

impl Opened {
    /// The returned dtype (`Want::output`).
    pub fn out_dtype(&self) -> DType {
        self.want.output(self.header.dtype, self.scaling.is_some())
    }

    /// Return float32 or float64 (`dtype=`), refusing a complex image.
    pub fn with_want(mut self, want: Want) -> Result<Self> {
        if want != Want::Native && self.header.dtype.is_complex() {
            return Err(Error::Value(format!(
                "dtype={} cannot hold a {} image; read it with dtype=None",
                want.name(),
                self.header.dtype.name()
            )));
        }
        self.want = want;
        Ok(self)
    }

    /// One past the range's last stored byte.
    pub(super) fn byte_end(&self) -> usize {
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

pub(super) fn plan(header: Header, sel: &Pick, source: Source) -> Result<Opened> {
    let scaling = header.scaling()?;
    let p = pick(&header.dims, sel)?;
    let ends_volume = p.start + p.len == element_count(&header.dims)?;
    let size = header.dtype.size();
    let offset = usize::try_from(header.vox_offset).ok();
    let byte_start = offset.and_then(|o| p.start.checked_mul(size)?.checked_add(o));
    let byte_len = p.len.checked_mul(size);
    let (Some(byte_start), Some(byte_len)) = (byte_start, byte_len) else {
        return overflow(&header);
    };
    if byte_start.checked_add(byte_len).is_none() {
        return overflow(&header);
    }
    Ok(Opened {
        header,
        scaling,
        out_shape: p.out_shape,
        n_elems: p.n,
        extensions: Vec::new(),
        byte_start,
        byte_len,
        ends_volume,
        source,
        gather: p.gather,
        want: Want::Native,
    })
}

/// Raise unless the selection lies inside the `have` bytes of the file or inflated stream.
pub(super) fn check_extent(p: &Opened, have: u64, what: &str) -> Result<()> {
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
pub fn plan_stream(stream: &[u8], sel: impl Into<Pick>) -> Result<Opened> {
    let len = header_len(stream).filter(|&l| stream.len() >= l);
    let len = len.ok_or_else(|| Error::Value("stream ends inside the NIfTI header".into()))?;
    let mut p = plan(parse_header(&stream[..len])?, &sel.into(), Source::Caller)?;
    check_extent(&p, stream.len() as u64, "inflated stream")?;
    p.extensions = nifti_ext::extensions_of(
        &p.header,
        p.header.vox_offset,
        stream.len() as u64,
        |at, n| {
            let s = usize::try_from(at).unwrap_or(usize::MAX);
            stream
                .get(s..s.saturating_add(n))
                .map(<[u8]>::to_vec)
                .ok_or_else(|| Error::Value("stream ends inside a header extension".into()))
        },
    )?;
    Ok(p)
}

/// The plan read from the first inflated bytes of `gz`: only the header is inflated.
fn plan_gz(gz: &File, sel: &Pick) -> Result<Opened> {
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

/// One past the last inflated byte a `.nii.gz` read of `sel` needs, from the header alone.
pub fn gz_end(gz: &File, sel: impl Into<Pick>) -> Result<usize> {
    Ok(plan_gz(gz, &sel.into())?.byte_end())
}

/// [`open`] for any NIfTI path: either file of a pair, else a single file.
pub fn open_any(path: &Path, sel: &Pick) -> Result<Opened> {
    match nifti_pair::open_path(path, sel)? {
        Some(pair) => Ok(pair),
        None => open(read_input(path, sel)?, sel),
    }
}

/// Parse the header and position on the selection. Nothing beyond a gzip header is inflated
/// here; `fill` inflates forward and stops at the selection's end.
pub fn open(input: Input, sel: impl Into<Pick>) -> Result<Opened> {
    let sel = sel.into();
    let file = match input {
        Input::File(f) => f,
        Input::Inflated(block) => {
            let mut p = plan_stream(&block, &sel)?;
            p.source = Source::Shared(block);
            return Ok(p);
        }
        Input::Gz(gz) => {
            let mut p = plan_gz(&gz, &sel)?;
            p.extensions = gz_extensions(&gz, &p.header)?;
            p.source = Source::Gz(gz);
            return Ok(p);
        }
    };
    let mut hdr = vec![0u8; 544];
    let got = read_up_to(&file, &mut hdr)?;
    let mut p = plan(parse_header(&hdr[..got])?, &sel, Source::File(file))?;
    let Source::File(f) = &p.source else {
        unreachable!()
    };
    let have = f.metadata()?.len();
    check_extent(&p, have, "file")?;
    p.extensions = file_extensions(f, &hdr[..got], &p.header, have)?;
    Ok(p)
}
