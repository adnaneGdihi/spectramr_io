//! The members of an `.npz`, as `NpzFile.files` names them, with each `.npy` member's shape and
//! dtype from its header: the central directory and the header bytes are read (a deflated
//! member is inflated only up to its header's end), never an array.
//!
//! Peak memory: the central directory plus one member header (at most [`MAX_HEADER`] bytes)
//! and, for a deflated member, the inflater's state.
//!
//! Differences from numpy (pinned in `native/tests/test_npz_list.py`): a member that is not an
//! `.npy` stream (no magic) or holds a structured dtype is listed with shape and dtype `None`
//! (numpy lists the name and parses it only when loaded); a header past [`MAX_HEADER`] raises.

use super::error::{Error, Result};
use super::npy::{header_end, parse_header};
use super::npz::{self, Bytes};
use super::staged;
use std::fs::File;
use std::path::Path;

/// Largest `.npy` header read for a listing; numpy's own default limit is 10000 bytes.
pub const MAX_HEADER: usize = 1 << 20;

/// `(name, shape, descr)` of a member; shape and descr are `None` where there is no npy header.
pub type Row = (String, Option<Vec<usize>>, Option<String>);

fn bounded(pre: &[u8]) -> Result<usize> {
    let end = header_end(pre)?;
    if end > MAX_HEADER {
        return Err(Error::Value(format!(
            "npy header of {end} bytes is above the {MAX_HEADER}-byte listing limit"
        )));
    }
    Ok(end)
}

fn row(file: &File, m: &npz::Member) -> Result<Row> {
    let none = || Ok((m.key.clone(), None, None));
    let head = match npz::read_member(file.try_clone()?, m)? {
        Bytes::Stored(f, offset) => {
            let mut magic = [0u8; 6];
            let n = m.size.min(6) as usize;
            std::os::unix::fs::FileExt::read_exact_at(&f, &mut magic[..n], offset)?;
            if &magic[..n] != b"\x93NUMPY" {
                return none();
            }
            let mut pre = vec![0u8; m.size.min(12) as usize];
            std::os::unix::fs::FileExt::read_exact_at(&f, &mut pre, offset)?;
            let end = bounded(&pre)?;
            if end as u64 > m.size {
                return Err(Error::Value(format!(
                    "member {:?}: the npy header runs past the member",
                    m.key
                )));
            }
            let mut head = vec![0u8; end];
            std::os::unix::fs::FileExt::read_exact_at(&f, &mut head, offset)?;
            head
        }
        Bytes::Deflated(mut st) => {
            let mut magic = [0u8; 6];
            let n = m.size.min(6) as usize;
            st.read_exact_at(0, &mut magic[..n], &m.key)?;
            if &magic[..n] != b"\x93NUMPY" {
                return none();
            }
            st.head(m.size, &m.key, bounded)?
        }
    };
    let from = if head[6] == 1 { 10 } else { 12 };
    let text = String::from_utf8_lossy(&head[from..]);
    match parse_header(&text) {
        Ok((descr, _, shape)) => Ok((m.key.clone(), Some(shape), Some(descr))),
        Err(Error::Unsupported(_)) => none(),
        Err(e) => Err(Error::Value(format!("member {:?}: {e}", m.key))),
    }
}

/// Every member in archive order.
pub fn members(path: &Path) -> Result<Vec<Row>> {
    let file = staged::open(path)?;
    npz::members(&file)?.iter().map(|m| row(&file, m)).collect()
}
