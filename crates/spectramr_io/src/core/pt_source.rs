//! The bytes of one storage member, from the stored zip member (read in place, one `pread` per
//! run) or from an inflated copy, and the element span a strided selection touches.

use super::error::{Error, Result};
use super::npz::{self, Member};
use super::select::Dim;
use super::staged;
use super::uninit::read_exact_at_par;
use std::fs::File;
use std::path::Path;

pub enum Source {
    /// The stored member's file and the offset of its first byte (storage element 0).
    File(File, u64),
    /// An inflated member: the whole storage.
    Memory(Vec<u8>),
    /// A member not yet opened: a dict read plans every tensor first and opens one file at a time.
    Pending(Member),
}

impl Source {
    /// The storage opened from the file at `path`; an already open source is returned as it is.
    pub fn bind(self, path: &Path) -> Result<Self> {
        let Self::Pending(member) = self else {
            return Ok(self);
        };
        Ok(match npz::read_member(staged::open(path)?, &member)? {
            npz::Bytes::Stored(file, at) => Self::File(file, at),
            npz::Bytes::Deflated(mut st) => {
                let mut buf = vec![0u8; member.size as usize];
                st.read_exact_at(0, &mut buf, &member.key)?;
                Self::Memory(buf)
            }
        })
    }

    /// `dst.len()` bytes at `at` from the start of the storage, refused past its end.
    pub fn read(&self, at: u64, dst: &mut [u8]) -> Result<()> {
        match self {
            Self::Pending(_) => Err(Error::Value("storage read before it was opened".into())),
            Self::File(f, base) => {
                let at = base
                    .checked_add(at)
                    .ok_or_else(|| Error::Value("storage offset overflows".into()))?;
                Ok(read_exact_at_par(f, dst, at)?)
            }
            Self::Memory(m) => {
                let start = usize::try_from(at)
                    .map_err(|_| Error::Value("storage offset overflows".into()))?;
                let end = start
                    .checked_add(dst.len())
                    .ok_or_else(|| Error::Value("storage read past its end".into()))?;
                let src = m
                    .get(start..end)
                    .ok_or_else(|| Error::Value("storage read past its end".into()))?;
                dst.copy_from_slice(src);
                Ok(())
            }
        }
    }
}

/// The storage element range `[lo, hi]` a selection touches, from its corner elements.
pub fn to_i64(v: usize) -> Result<i64> {
    i64::try_from(v).map_err(|_| Error::Value("element index overflows".into()))
}

pub fn span(offset: i64, dims: &[Dim], strides: &[usize]) -> Result<(i64, i64)> {
    let (mut lo, mut hi) = (offset, offset);
    for (d, &s) in dims.iter().zip(strides) {
        let s = to_i64(s)?;
        let a = to_i64(d.at(0))?.checked_mul(s);
        let b = to_i64(d.at(d.count - 1))?.checked_mul(s);
        let (a, b) = (
            a.ok_or_else(|| Error::Value("element index overflows".into()))?,
            b.ok_or_else(|| Error::Value("element index overflows".into()))?,
        );
        lo = lo
            .checked_add(a.min(b))
            .ok_or_else(|| Error::Value("element index overflows".into()))?;
        hi = hi
            .checked_add(a.max(b))
            .ok_or_else(|| Error::Value("element index overflows".into()))?;
    }
    Ok((lo, hi))
}
