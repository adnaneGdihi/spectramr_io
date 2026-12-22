//! The flattening-grid companion of a cortical-surface volume (`cortical_surface_dataset.py`),
//! read by suffix into one C-order float32 array of the file's own shape: a GIFTI's first
//! `DataArray` and a CIFTI-2 matrix as `read_gifti` and `read_cifti` return them, else an `.npy`
//! array `.astype(float32)` (the owner's `grid_suffix` may name it anything).
//!
//! A FreeSurfer morph file is refused: it holds one scalar per vertex, `(V,)`, and
//! `grid_sample` needs `(H, W, 2)` coordinates.
//!
//! Equivalence: bitwise. Peak memory: the reader's array, twice for a column-major file.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::npy::Npy;
use super::super::core::refusal::Refusal;
use super::super::core::{cifti, gifti};
use super::super::sample::Array;
use super::held::{held, held_permuted};
use super::steps::read_file;
use super::suffix::suffix;
use std::path::Path;

type Read = fn(&str) -> Result<Array<'static>>;

/// `(suffix, the format's name in an error, its reader)`; a suffix not listed is read as `.npy`.
const READS: &[(&str, &str, Read)] = &[
    (".gii", "GIFTI", gifti_grid),
    (".nii", "CIFTI", cifti_grid),
    (".nii.gz", "CIFTI", cifti_grid),
];

/// Column-major `data` of `shape` as a C-order array.
fn from_fortran(shape: &[usize], data: Vec<f32>) -> Result<Array<'static>> {
    let reversed: Vec<usize> = shape.iter().rev().copied().collect();
    let perm: Vec<usize> = (0..shape.len()).rev().collect();
    held_permuted(Array::owned(&reversed, data)?, None, DType::F32, &perm)
}

fn gifti_grid(path: &str) -> Result<Array<'static>> {
    let s = gifti::read_gifti(Path::new(path))?;
    if s.fortran {
        return from_fortran(&s.shape, s.data);
    }
    Array::owned(&s.shape, s.data)
}

fn cifti_grid(path: &str) -> Result<Array<'static>> {
    let c = cifti::read_cifti(Path::new(path))?;
    from_fortran(&c.shape, c.data)
}

fn npy_grid(path: &str) -> Result<Array<'static>> {
    held(read_file::<Npy>(path)?, DType::F32)
}

/// The grid at `path`; a failed read is the owner's `OSError` naming the format and the file.
pub(super) fn grid(path: &str) -> Result<Array<'static>> {
    let suffix = suffix(path);
    if suffix == ".curv" {
        return Err(Refusal::not_served(
            "CorticalSurfaceDataset",
            &format!("the FreeSurfer grid companion {path:?}"),
            Some("it holds one scalar per vertex, not the (H, W, 2) coordinates of a grid"),
        )
        .into());
    }
    let (kind, read) = READS
        .iter()
        .find(|r| r.0 == suffix)
        .map_or(("npy", npy_grid as Read), |r| (r.1, r.2));
    read(path).map_err(|e| {
        Error::Io(format!(
            "cortical surface: {kind} read failed for {path}: {e}"
        ))
    })
}
