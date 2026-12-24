//! FreeSurfer per-vertex morphometry files (`lh.curv`, `lh.thickness`, ...), as nibabel's
//! `freesurfer.read_morph_data` reads them: a 3-byte big-endian magic, then either the new
//! format (magic 0xFFFFFF: vertex count, face count, values per vertex, big-endian float32) or
//! the old one (the magic is the vertex count, a 3-byte face count, big-endian int16 / 100).
//!
//! Peak memory: the file's values once. Differences from nibabel, each pinned in
//! `freesurfer_tests.rs`: a file that holds fewer values than its header declares raises (nibabel
//! returns the short array), and the old format's `int16 / 100` is rounded to float32.

use super::error::{Error, Result};
use super::staged;
use std::path::Path;

const NEW_MAGIC: u32 = 0x00FF_FFFF;

fn short(path: &Path, field: &str) -> Error {
    Error::Value(format!("{}: file ends inside {field}", path.display()))
}

fn be3(b: &[u8]) -> u32 {
    (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2])
}

/// The values of a morphometry file as float32.
pub fn read_morph_data(path: &Path) -> Result<Vec<f32>> {
    let raw = staged::read(path)?;
    let head = raw.get(..3).ok_or_else(|| short(path, "the magic"))?;
    let magic = be3(head);
    if magic == NEW_MAGIC {
        let words = raw.get(3..15).ok_or_else(|| short(path, "the header"))?;
        let word = |k: usize| i32::from_be_bytes(words[4 * k..4 * k + 4].try_into().unwrap());
        let n = usize::try_from(word(0)).map_err(|_| {
            Error::Value(format!(
                "{}: vertex count {} is negative",
                path.display(),
                word(0)
            ))
        })?;
        let body = raw.get(15..).unwrap_or_default();
        let need = n.checked_mul(4).filter(|&b| b <= body.len());
        let need = need.ok_or_else(|| {
            Error::Value(format!(
                "{}: header declares {n} vertices but the file holds {} bytes of values",
                path.display(),
                body.len()
            ))
        })?;
        return Ok(body[..need]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_be_bytes(*c))
            .collect());
    }
    // Old format: the vertex count is the magic; a 3-byte face count follows.
    let n = magic as usize;
    let body = raw.get(6..).ok_or_else(|| short(path, "the header"))?;
    if n.checked_mul(2).is_none_or(|b| b > body.len()) {
        return Err(Error::Value(format!(
            "{}: header declares {n} vertices but the file holds {} bytes of values",
            path.display(),
            body.len()
        )));
    }
    Ok(body[..2 * n]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| (f64::from(i16::from_be_bytes(*c)) / 100.0) as f32)
        .collect())
}

#[cfg(test)]
#[path = "freesurfer_tests.rs"]
mod tests;
