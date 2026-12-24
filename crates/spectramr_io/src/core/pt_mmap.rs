//! A tensor of a `.pt` archive as a zero-copy view of the file (`torch.load(mmap=True)`): the pages
//! are mapped read-only and demand-paged, so nothing is read until an element is touched. Host-side
//! file I/O; there is no device path.
//!
//! A view exists only when the storage member is stored (not deflated) and its first element is
//! aligned for the dtype; otherwise it raises, and the caller reads a copy with `read_pt`. float16
//! and bfloat16 are raw 16-bit words, as in `read_pt`. Truncating the file under a live view makes
//! a touch of the lost pages fault (SIGBUS), as with any `mmap`; the mapping is private and
//! read-only, so a write through the view faults too.

use super::dtype::DType;
use super::error::{Error, Result};
use super::npz;
use super::pt_read::PtTensor;
use super::pt_source::Source;
use super::staged;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::Arc;

/// A whole file mapped read-only; unmapped when the last view drops it.
pub struct Mapping {
    ptr: *const u8,
    len: usize,
}

// SAFETY: the mapping is read-only and never moved; a shared `*const u8` into it is sound to send.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let file = staged::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| Error::Value("file too large to map".into()))?;
        if len == 0 {
            return Err(Error::Value(format!("{} is empty", path.display())));
        }
        // SAFETY: a fresh private read-only mapping of `len` bytes of an open file; checked below.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(Error::Io(format!(
                "mmap {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            )));
        }
        Ok(Arc::new(Self {
            ptr: ptr.cast(),
            len,
        }))
    }
}

impl Mapping {
    fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes for as long as `self` lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`len` are exactly what `mmap` returned and took; dropped once.
        unsafe { libc::munmap(self.ptr.cast_mut().cast(), self.len) };
    }
}

/// One tensor over a [`Mapping`]: dtype, shape, element strides and the byte offset of element
/// `[0, ..., 0]`, every extent of it checked inside the mapping.
pub struct View {
    pub map: Arc<Mapping>,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    at: usize,
}

impl View {
    /// The address of element `[0, ..., 0]`; valid while `map` lives.
    pub fn ptr(&self) -> *const u8 {
        // SAFETY: `at` was checked to lie inside the mapping.
        unsafe { self.map.ptr.add(self.at) }
    }
}

/// The alignment numpy requires of `dt`: its scalar size (half of a complex pair).
fn align(dt: DType) -> usize {
    match dt {
        DType::C64 | DType::C128 => dt.size() / 2,
        _ => dt.size(),
    }
}

impl PtTensor {
    /// The tensor as a view of `map`, which must map the file `path` it was planned from.
    pub fn view(&self, map: &Arc<Mapping>, path: &Path) -> Result<View> {
        let Source::Pending(member) = &self.src else {
            return Err(Error::Value("a view needs an unopened storage".into()));
        };
        let esize = self.elem.dtype.size();
        let Some(at) = npz::stored_in(map.bytes(), member)? else {
            return Err(Error::Unsupported(format!(
                "storage {} of {} is compressed and cannot be mapped; re-save it with torch.save \
                 (stored), or read a copy with read_pt",
                self.storage_key,
                path.display()
            )));
        };
        let bad = || Error::Value("tensor extent overflows".into());
        let first = (self.offset as u64)
            .checked_mul(esize as u64)
            .and_then(|b| b.checked_add(at))
            .ok_or_else(bad)?;
        let nbytes = self.numel.checked_mul(esize as u64).ok_or_else(bad)?;
        if at
            .checked_add(nbytes)
            .is_none_or(|end| end > map.len as u64)
            || first > at + nbytes
        {
            return Err(Error::Value("storage runs past the end of the file".into()));
        }
        if self.shape.iter().all(|&d| d > 0) {
            let last = self
                .shape
                .iter()
                .zip(&self.strides)
                .try_fold(self.offset as u64, |n, (&d, &s)| {
                    (d as u64 - 1).checked_mul(s as u64)?.checked_add(n)
                })
                .ok_or_else(bad)?;
            if last >= self.numel {
                return Err(Error::Value("tensor reaches past its storage".into()));
            }
            if first % align(self.elem.dtype) as u64 != 0 {
                return Err(Error::Unsupported(format!(
                    "storage {} of {} starts at byte {first}, not aligned to {} for {}; it cannot be \
                     mapped, read a copy with read_pt",
                    self.storage_key,
                    path.display(),
                    align(self.elem.dtype),
                    self.elem.torch
                )));
            }
        }
        Ok(View {
            map: Arc::clone(map),
            dtype: self.elem.dtype,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            at: usize::try_from(first).map_err(|_| bad())?,
        })
    }
}
