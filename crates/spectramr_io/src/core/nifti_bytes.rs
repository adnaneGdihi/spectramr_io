//! NIfTI from an in-memory buffer, as nibabel's `Nifti1Image.from_bytes` reads one: the
//! single-file layout (`n+1`/`n+2` magic, header then voxels) decoded with the file reader's own
//! planner and scaling. A buffer that starts with the gzip magic is inflated first (nibabel
//! needs the caller to do it); every member is read, and the result may not exceed what deflate
//! can expand from the buffer's length.
//!
//! Peak memory: the inflated stream (a plain buffer is borrowed, not copied) plus the output.
//!
//! Differences from `from_bytes`, each pinned in `tests/test_nifti_bytes.py`: gzip input is
//! accepted; a pair header (`ni1` magic) raises, naming the pair; the result is the file
//! reader's (Fortran-ordered, float32 when scaled, native-endian), not a lazy proxy.

use super::error::{Error, Result};
use super::limits::inflate_bound;
use super::nifti_data::{Opened, plan_stream};
use super::volume_gather::Pick;
use flate2::read::MultiGzDecoder;
use std::borrow::Cow;
use std::io::Read;

/// The plan for `data` and the inflated stream it decodes from.
pub fn open_bytes(data: &[u8], sel: impl Into<Pick>) -> Result<(Opened, Cow<'_, [u8]>)> {
    let stream = match data.starts_with(&[0x1f, 0x8b]) {
        false => Cow::Borrowed(data),
        true => Cow::Owned(inflate(data)?),
    };
    let opened = plan_stream(&stream, sel)?;
    Ok((opened, stream))
}

fn inflate(data: &[u8]) -> Result<Vec<u8>> {
    let bound = inflate_bound(data.len() as u64).saturating_add(1024);
    let mut out = Vec::new();
    let got = MultiGzDecoder::new(data)
        .take(bound.saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| Error::Value(format!("gzip buffer does not inflate: {e}")))?;
    if got as u64 > bound {
        return Err(Error::Value(format!(
            "gzip buffer of {} bytes inflates past what deflate can expand ({bound})",
            data.len()
        )));
    }
    Ok(out)
}

#[cfg(test)]
#[path = "nifti_bytes_tests.rs"]
mod tests;
