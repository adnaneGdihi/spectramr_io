//! MATLAB `.mat` as a `Reader`: one variable, or a field of a 1x1 struct (`key="var/field"`),
//! with the axes the retired `MatStrategy` returned: v5 in MATLAB's dims and memory order
//! (`Order::F`, as scipy), v7.3 in the HDF5 dataspace's (`Order::C`, as h5py), so the same
//! variable comes back transposed between the two versions; `attrs["matlab_dims"]` gives
//! MATLAB's dims for v7.3. The version is read from the header text: `MATLAB 5.0` is the v5
//! path (`mat5`, `mat5_decode`), `MATLAB 7.3` is HDF5 (`mat73`).
//!
//! Peak memory: output + one selection run's stored bytes (v5) or the HDF5 reader's chunk
//! buffers (v7.3). A compressed v5 variable streams: no whole-variable inflate, and the output is
//! bounded by deflate's 1032:1 expansion of the compressed length. No threads.
//!
//! Equivalence: bitwise against `scipy.io.loadmat` for v5 and against h5py's `[()]` for v7.3
//! (shape, axis order and values); native/tests/test_mat.py, and against the retired
//! `MatStrategy` in native/tests/goldens/mat_strategy.npz. Differences, each pinned:
//! - only unit-step slices, as the other readers; a field path reaches 1x1 structs only;
//! - cell, object, sparse, char and multi-element struct variables raise `NotImplementedError`;
//! - logicals are uint8 0/1, as loadmat and h5py return them;
//! - v7.0 raises: write v5 (`-v7`) or v7.3.

use super::error::{Error, Result};
use super::mat5::V5;
use super::mat5_decode::decode;
use super::mat73::V73;
use super::reader::{Attrs, Layout, Reader};
use super::select::Selector;
use super::staged;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub enum MatSource {
    V5(V5),
    V73(V73),
}

impl Reader for MatSource {
    const FORMAT: &'static str = "mat";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let file = staged::open(path)?;
        let mut head = [0u8; 20];
        let n = file.read_at(&mut head, 0)?;
        let head = &head[..n];
        if head.starts_with(b"MATLAB 5.0 MAT-file") {
            return Ok(MatSource::V5(V5::open(file, sel)?));
        }
        if head.starts_with(b"MATLAB 7.3 MAT-file") {
            let p = path
                .to_str()
                .ok_or_else(|| Error::Value("path is not valid UTF-8".into()))?;
            return Ok(MatSource::V73(V73::open(p, sel)?));
        }
        if head.starts_with(b"MATLAB 7.0") {
            return Err(Error::Unsupported(
                "MAT v7.0 files; save with -v7 or -v7.3".into(),
            ));
        }
        Err(Error::Value("not a MATLAB v5 or v7.3 .mat file".into()))
    }

    fn layout(&self) -> Layout {
        match self {
            MatSource::V5(v) => v.layout(),
            MatSource::V73(v) => v.layout(),
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        Ok(match self {
            MatSource::V5(v) => v.attrs(),
            MatSource::V73(v) => v.attrs(),
        })
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        let want = self.layout().nbytes()?;
        if out.len() != want {
            return Err(Error::Value(format!(
                "output buffer holds {} bytes; the selection is {want}",
                out.len()
            )));
        }
        match self {
            MatSource::V5(v) => decode(&v, out),
            MatSource::V73(v) => v.read_into(out),
        }
    }
}

#[cfg(test)]
#[path = "mat_tests.rs"]
pub(in crate::core) mod tests;

#[cfg(test)]
#[path = "mat_bound_tests.rs"]
mod bound_tests;
