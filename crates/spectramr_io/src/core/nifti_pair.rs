//! NIfTI header/image pairs: `x.hdr` + `x.img`, or `x.hdr.gz` + `x.img.gz`, named by either file.
//!
//! The sibling is found as nibabel's `types_filenames` does: the extension matches
//! case-insensitively, the partner's extension takes the case of an all-upper or all-lower one
//! (a mixed-case one gets the lower-case spelling) and a trailing `.gz` is carried over. The
//! header's `vox_offset` is applied inside the `.img` (0 for what nibabel writes, honoured as
//! stored otherwise) and an `.img` longer than the data is accepted, as nibabel does.
//!
//! Differences from nibabel, each pinned in `tests/test_nifti_pair.py`:
//! - a `.hdr` without the `ni1`/`ni2` magic (Analyze 7.5, or a single-file `n+1` header) raises,
//!   where `nib.load` falls back to `AnalyzeImage`;
//! - `.bz2` and `.zst` pairs raise by name; only gzip is inflated;
//! - both files must exist for a voxel read, and for a header-only read given the `.img`.
//!
//! Peak memory: the whole `.hdr` (inflated for `.hdr.gz`, capped at 64 MiB) plus what the
//! selection needs from the `.img`, exactly as for a `.nii` / `.nii.gz`.

use super::limits::{inflate_bound, try_zeroed};
use super::nifti::{Error, Header, Result, fmt_err, parse_pair_header};
use super::nifti_data::{Opened, Source, check_extent, plan};
use super::nifti_ext;
use super::nifti_gzip::Stream;
use super::volume_gather::Pick;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// A `.hdr` file's size past which it is refused: a header and its extensions are kilobytes.
const MAX_HDR: usize = 64 << 20;

pub struct Names {
    pub hdr: PathBuf,
    pub img: PathBuf,
}

/// The pair `path` names, `None` when its extension is neither `.hdr` nor `.img` (optionally
/// followed by `.gz`). Raises when the partner a read needs is missing or the compression is not gzip.
pub fn resolve(path: &Path, header_only: bool) -> Result<Option<Names>> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Ok(None);
    };
    let lower = name.to_ascii_lowercase();
    let mut body = name;
    let mut tail = "";
    for suffix in [".gz", ".bz2", ".zst"] {
        if lower.ends_with(suffix) {
            (body, tail) = name.split_at(name.len() - suffix.len());
            break;
        }
    }
    let Some(dot) = body.rfind('.') else {
        return Ok(None);
    };
    let (stem, ext) = body.split_at(dot);
    let is_hdr = match ext.to_ascii_lowercase().as_str() {
        ".hdr" => true,
        ".img" => false,
        _ => return Ok(None),
    };
    if !matches!(tail.to_ascii_lowercase().as_str(), "" | ".gz") {
        return fmt_err(format!(
            "{name}: only gzip-compressed NIfTI pairs are read, not {tail}"
        ));
    }
    let partner = if ext == ext.to_ascii_uppercase() {
        ["HDR", "IMG"]
    } else {
        ["hdr", "img"]
    };
    let other = format!("{stem}.{}{tail}", partner[usize::from(is_hdr)]);
    let other = path.with_file_name(other);
    // nibabel reads a header without touching the `.img`, so a header-only read of a `.hdr` does not need it.
    if !other.is_file() && !(header_only && is_hdr) {
        let (have, want) = if is_hdr {
            ("header", "image")
        } else {
            ("image", "header")
        };
        return Err(Error::Io(format!(
            "NIfTI pair: the {want} file {} of the {have} file {} does not exist",
            other.display(),
            path.display()
        )));
    }
    Ok(Some(if is_hdr {
        Names {
            hdr: path.to_path_buf(),
            img: other,
        }
    } else {
        Names {
            hdr: other,
            img: path.to_path_buf(),
        }
    }))
}

fn is_gzip(f: &File) -> Result<bool> {
    let mut magic = [0u8; 2];
    Ok(f.read_at(&mut magic, 0)? == 2 && magic == [0x1f, 0x8b])
}

/// The whole `.hdr` file, inflated when gzip.
fn hdr_bytes(path: &Path) -> Result<Vec<u8>> {
    let f = File::open(path)?;
    let too_big = || {
        Error::Value(format!(
            "{}: NIfTI header file over {MAX_HDR} bytes",
            path.display()
        ))
    };
    if !is_gzip(&f)? {
        let len = usize::try_from(f.metadata()?.len()).map_err(|_| too_big())?;
        if len > MAX_HDR {
            return Err(too_big());
        }
        let mut v = try_zeroed::<u8>(len, "the NIfTI header file")?;
        f.read_exact_at(&mut v, 0)?;
        return Ok(v);
    }
    let (mut s, mut v) = (Stream::of_file(&f), Vec::new());
    let mut chunk = vec![0u8; 64 << 10];
    loop {
        let got = s.read_up_to(&mut chunk)?;
        v.extend_from_slice(&chunk[..got]);
        if v.len() > MAX_HDR {
            return Err(too_big());
        }
        if got < chunk.len() {
            break;
        }
    }
    s.verify_to_end()?;
    Ok(v)
}

/// The header of the pair and its extension records, which run to the end of the `.hdr`.
pub fn read_header(names: &Names) -> Result<(Header, Vec<(i64, i64)>)> {
    let bytes = hdr_bytes(&names.hdr)?;
    let h = parse_pair_header(&bytes)
        .map_err(|e| Error::Value(format!("{}: {e}", names.hdr.display())))?;
    let walk = Header {
        vox_offset: bytes.len() as u64,
        ..h.clone()
    };
    let ext = nifti_ext::extensions_of(&walk, bytes.len() as u64, |at, n| {
        let s = usize::try_from(at).unwrap_or(usize::MAX);
        bytes
            .get(s..s.saturating_add(n))
            .map(<[u8]>::to_vec)
            .ok_or_else(|| Error::Value("the .hdr ends inside a header extension".into()))
    })?;
    Ok((h, ext))
}

/// Parse the pair's header and position on `sel` in its `.img`.
pub fn open(names: &Names, sel: &Pick) -> Result<Opened> {
    let (header, ext) = read_header(names)?;
    let img = File::open(&names.img)?;
    let packed = img.metadata()?.len();
    let (source, have, what) = if is_gzip(&img)? {
        (
            Source::Gz(img),
            inflate_bound(packed),
            "largest stream this image can inflate to",
        )
    } else {
        (Source::File(img), packed, "image file")
    };
    let mut p = plan(header, sel, source)?;
    check_extent(&p, have, what)?;
    p.extensions = ext;
    Ok(p)
}

/// [`open`] for the pair `path` names; `None` when it names a single file.
pub fn open_path(path: &Path, sel: &Pick) -> Result<Option<Opened>> {
    resolve(path, false)?.map(|n| open(&n, sel)).transpose()
}
