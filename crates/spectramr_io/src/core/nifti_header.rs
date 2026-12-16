//! Header-only NIfTI read (`read_nifti_header`): the attrs a `read_nifti` returns, with no voxel
//! decoded, for `.nii`, `.nii.gz` and the `.hdr` of a pair.
//!
//! Peak memory: 544 header bytes for `.nii`/`.hdr`; for `.nii.gz` the inflater's 256 KiB input
//! buffer and window plus 540 inflated bytes. Extension records are read 8 bytes at a time and
//! their contents skipped. Nothing grows with the array.
//!
//! Differences from `nib.load` + the header accessors, each pinned in `native/tests/test_headers_nifti.py`:
//! - nothing is checked against the data's extent, as nibabel (a truncated file still gives its
//!   header); the reader cache is bypassed, so a header read never inflates a whole stream;
//! - `scaling_applied` says whether a read would scale (nibabel has no such field);
//! - a pair's extensions are listed to the end of the `.hdr` (`test_pair_header`).

use super::error::{Error, Result};
use super::nifti::{header_len, parse_header, parse_pair_header};
use super::nifti_data::{file_extensions, gz_extensions, read_up_to};
use super::nifti_ext;
use super::nifti_float::Want;
use super::nifti_gzip::Stream;
use super::nifti_source::record_attrs;
use super::reader::Attrs;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

fn is_pair_header(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("hdr"))
}

/// The record attrs of `path` from its header alone.
pub fn header(path: &Path) -> Result<Attrs> {
    let file = File::open(path)?;
    let mut magic = [0u8; 2];
    let gz = file.read_at(&mut magic, 0)? == 2 && magic == [0x1f, 0x8b];
    let mut head = [0u8; 544];
    let got = if gz {
        Stream::of_file(&file).read_up_to(&mut head[..540])?
    } else {
        read_up_to(&file, &mut head)?
    };
    let len = header_len(&head[..got]).filter(|&l| got >= l);
    let len = len.ok_or_else(|| Error::Value("file ends inside the NIfTI header".into()))?;
    let pair = is_pair_header(path);
    let h = if pair {
        parse_pair_header(&head[..len])?
    } else {
        parse_header(&head[..len])?
    };
    // nibabel's load reads the slope and intercept and raises on a valid slope without an intercept.
    let scaled = h.scaling()?.is_some();
    let have = file.metadata()?.len();
    let extensions = if gz {
        gz_extensions(&file, &h)?
    } else if pair {
        // A pair's extensions run to the end of the `.hdr`, which has no vox_offset to stop at.
        let flag_at = if h.version == 2 { 540u64 } else { 348 };
        if have < flag_at + 4 {
            Vec::new()
        } else {
            nifti_ext::list(
                head.get(flag_at as usize).copied().unwrap_or(0),
                flag_at + 4,
                have,
                have,
                h.big_endian,
                |at| {
                    let mut b = [0u8; 8];
                    file.read_exact_at(&mut b, at)?;
                    Ok(b)
                },
            )?
        }
    } else {
        file_extensions(&file, &head[..got], &h, have)?
    };
    record_attrs(
        &h,
        scaled,
        Want::Native.output(h.dtype, scaled),
        &extensions,
    )
}
