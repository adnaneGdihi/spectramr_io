//! BART `.cfl`/`.hdr` as a `Reader`: the array the `.hdr` dim vector describes, decoded from the
//! raw little-endian `complex64` payload. Logical indices are BART's: the result's index
//! `[i0, .., i15]` is the element BART addresses so, with the first dim varying fastest in the
//! file. The result is Fortran-ordered (`Order::F`), so a selection is decoded run by run with
//! no transpose; `BartCflStrategy` returns the same logical array C-contiguous.
//!
//! Peak memory: output only. Each run of the selection is one `pread` into the output, split
//! across the `scoped_par` threads when it is several MiB; no scratch. The header dims and the `.cfl` length are checked in `open`, before the
//! binding allocates the output.
//!
//! Equivalence: bitwise against `BartCflStrategy().load(p)["data"]` (native/tests/test_cfl.py).
//! Differences from that reader, each pinned:
//! - at most 16 dims (BART's `DIMS`), each a non-negative integer; Python accepts any count and
//!   fails late, in `reshape`;
//! - unit-step slices only, as the native HDF5 reader; a negative or stepped slice raises;
//! - the array is F-contiguous, not C-contiguous; `np.ascontiguousarray` gives Python's layout;
//! - a dataset key raises, since a pair holds one array;
//! - a missing `.hdr` or `.cfl` raises `OSError`, where Python raises `FileNotFoundError`
//!   (a subclass of it).

use super::dtype::DType;
use super::error::{Error, Result};
use super::reader::{Attr, Attrs, Layout, Order, Reader, shape_attr};
use super::select::{Dim, Selector, for_each_run, out_shape, resolve};
use super::shape::count;
use super::staged;
use super::uninit;
use std::fs::File;
use std::io::Read;
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};

/// BART's `DIMS`: the most dimensions a `.hdr` may list.
const MAX_DIMS: usize = 16;
/// Largest `.hdr` read: a dims line and comments fit in far less.
const MAX_HDR_BYTES: u64 = 64 * 1024;
/// Bytes per `complex64` element.
const ELEM: usize = 8;

pub struct Cfl {
    file: File,
    path: PathBuf,
    dims: Vec<usize>,
    sel: Vec<Dim>,
}

/// The `.hdr` dim vector: the first line that is neither blank nor a `#` comment.
pub fn parse_dims(text: &str) -> Result<Vec<usize>> {
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .ok_or_else(|| Error::Value("BART header contains no dimension line".into()))?;
    let dims = line
        .split_whitespace()
        .map(|t| {
            t.parse::<usize>().map_err(|_| {
                Error::Value(format!(
                    "BART header dimension {t:?} is not a non-negative integer"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if dims.len() > MAX_DIMS {
        return Err(Error::Value(format!(
            "BART header has {} dimensions; at most {MAX_DIMS} are allowed",
            dims.len()
        )));
    }
    Ok(dims)
}

/// The `.hdr` text, read through a bounded reader: more than `MAX_HDR_BYTES` is refused.
fn read_hdr(hdr: &Path) -> Result<String> {
    let io = |e: std::io::Error| Error::Io(format!("BART header {}: {e}", hdr.display()));
    let mut text = String::new();
    staged::open(hdr)
        .map_err(io)?
        .take(MAX_HDR_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(io)?;
    if text.len() as u64 > MAX_HDR_BYTES {
        return Err(Error::Value(format!(
            "BART header {} is over {MAX_HDR_BYTES} bytes; a header is one dims line",
            hdr.display()
        )));
    }
    Ok(text)
}

/// The element count of `dims`, or `Value` when the product overflows.
fn element_count(dims: &[usize]) -> Result<u64> {
    count(dims)
        .map(|n| n as u64)
        .ok_or_else(|| Error::Value(format!("BART dims {dims:?} overflow the element count")))
}

/// `.cfl` and `.hdr` from a path given as the `.cfl`, the `.hdr` or the bare basename.
fn pair(path: &Path) -> (PathBuf, PathBuf) {
    let base = if path.extension().is_some_and(|e| e == "cfl") {
        path.with_extension("")
    } else {
        path.to_path_buf()
    };
    (base.with_extension("hdr"), base.with_extension("cfl"))
}

impl Reader for Cfl {
    const FORMAT: &'static str = "bart_cfl";
    const WRITES_EVERY_BYTE: bool = true;

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        if let Some(key) = &sel.key {
            return Err(Error::Value(format!(
                "a BART .cfl pair holds one array; got key {key:?}"
            )));
        }
        let (hdr, cfl) = pair(path);
        let text = read_hdr(&hdr)?;
        let dims = parse_dims(&text)?;
        let file = staged::open(&cfl)
            .map_err(|e| Error::Io(format!("BART payload {}: {e}", cfl.display())))?;
        let len = file.metadata()?.len();
        let count = element_count(&dims)?;
        if count.checked_mul(ELEM as u64) != Some(len) {
            return Err(Error::Value(format!(
                "BART dim/payload mismatch for {}: header dims {dims:?} imply {count} complex64 \
                 samples but the .cfl holds {}",
                cfl.display(),
                len / ELEM as u64
            )));
        }
        let sel = resolve(&sel.items, &dims)?;
        if let Some((k, _)) = sel.iter().enumerate().find(|(_, d)| !d.is_unit()) {
            return Err(Error::Value(format!(
                "axis {k}: only unit-step slices are read natively"
            )));
        }
        Ok(Cfl {
            file,
            path: cfl,
            dims,
            sel,
        })
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: DType::C64,
            shape: out_shape(&self.sel),
            order: Order::F,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        Ok(vec![
            ("source_format".into(), "bart_cfl".into()),
            ("bart_dims".into(), shape_attr(&self.dims)),
            (
                "source_path".into(),
                Attr::Str(self.path.display().to_string()),
            ),
            ("disk_dtype".into(), Attr::Dtype(DType::C64.name().into())),
        ])
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        // SAFETY: read_into_uninit stores only pread bytes, so `out` stays initialised.
        self.read_into_uninit(unsafe { uninit::as_uninit(out) })
    }

    /// Decodes runs of the selection in order, one `pread` each, straight into `out`. The file is
    /// column-major, so the selection's Fortran order is the C order of the reversed shape and dims.
    fn read_into_uninit(self, out: &mut [MaybeUninit<u8>]) -> Result<()> {
        let shape: Vec<usize> = self.dims.iter().rev().copied().collect();
        let dims: Vec<Dim> = self.sel.iter().rev().copied().collect();
        let mut at = 0usize;
        for_each_run(&shape, &dims, |src, n| -> Result<()> {
            let bytes = n
                .checked_mul(ELEM)
                .ok_or_else(|| Error::Value("selection run overflows".into()))?;
            let end = at
                .checked_add(bytes)
                .ok_or_else(|| Error::Value("selection run overflows".into()))?;
            let dst = out.get_mut(at..end).ok_or_else(|| {
                Error::Value("output buffer is smaller than the selection".into())
            })?;
            let offset = (src as u64)
                .checked_mul(ELEM as u64)
                .ok_or_else(|| Error::Value("selection offset overflows".into()))?;
            uninit::pread_exact_par(&self.file, dst, offset)?;
            at = end;
            Ok(())
        })?;
        if at != out.len() {
            return Err(Error::Value(format!(
                "output buffer holds {} bytes; the selection is {at}",
                out.len()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "cfl_tests.rs"]
mod tests;
