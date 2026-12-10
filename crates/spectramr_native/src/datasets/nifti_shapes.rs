//! The images of the `NiftiImages` owners whose shape is not `NiftiStrategy.load`'s:
//!
//! - `OracleBssfpDataset` (`oracle_bssfp_dataset.py`, family `oracle_bssfp`): each file read as
//!   `NiftiStrategy` does, every singleton axis squeezed (`.squeeze()`); the stack must then be
//!   `(H, W, 2N)` and is served `(2N, H, W, 1)`, the B0 map `(H, W)` -> `(1, H, W, 1)`.
//! - `FMRIBoldSeriesDataset` (`fmri_bold_series_dataset.py`, family `fmri_bold_series`):
//!   `_read_volume` (a NIfTI read `.to(float32)`, an `.npy` read as stored), then `as_float`; the
//!   series must be 4-D `(H, W, D, T)` and is served `(T, H, W, D)`.
//!
//! Equivalence: bitwise (reads, casts and permutations).

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::nifti_data::Opened;
use super::super::core::npy::Npy;
use super::super::core::reader::Reader;
use super::super::core::refusal::Refusal;
use super::super::core::select::Selector;
use super::super::kernels::math::permute::permute_bytes;
use super::super::sample::Array;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::pyrepr;
use super::held::held_permuted;
use super::nifti_volume::read_raw;
use super::steps::read_file;
use std::path::Path;

/// The per-owner image shape of a `NiftiImages` family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// `NiftiStrategy.load`'s `(C, X, Y, Z)`.
    Volume,
    Bssfp,
    Series,
}

impl Shape {
    /// The shape of `volume` member `layout`; the table admits only its members' values.
    pub fn of(layout: &str) -> Shape {
        match layout {
            "bssfp" => Shape::Bssfp,
            "series" => Shape::Series,
            _ => Shape::Volume,
        }
    }
}

/// `x` permuted by `perm` (axes of `x`), into a new array of `shape` (in `x`'s dtype).
pub(super) fn permuted(
    x: &Array<'static>,
    perm: &[usize],
    shape: &[usize],
) -> Result<Array<'static>> {
    let mut out = Array::zeros_of(x.dtype(), shape)?;
    permute_bytes(
        x.bytes(),
        x.dtype().size(),
        x.shape(),
        perm,
        out.bytes_mut()?,
        1,
    )?;
    Ok(out)
}

/// `t.squeeze()`: every axis of size one dropped.
fn squeezed(x: Array<'static>) -> Result<Array<'static>> {
    let shape: Vec<usize> = x.shape().iter().copied().filter(|&n| n != 1).collect();
    x.reshaped(&shape)
}

/// `_load_stack`: the squeezed `(H, W, 2N)` stack as `(2N, H, W, 1)`.
pub fn bssfp_stack(x: Array<'static>) -> Result<Array<'static>> {
    let x = squeezed(x)?;
    let sh = x.shape().to_vec();
    if sh.len() != 3 || sh[2] % 2 != 0 {
        return Err(Error::Value(format!(
            "oracle_bssfp stack must be a real-interleaved [H, W, 2N] NIfTI (even channel axis \
             = N real + N imag), got shape {}.",
            pyrepr::shape(&sh)
        )));
    }
    permuted(&x, &[2, 0, 1], &[sh[2], sh[0], sh[1]])?.reshaped(&[sh[2], sh[0], sh[1], 1])
}

/// `_load_map`, then `unsqueeze(-1)`: a squeezed 2-D map gains a leading axis, then a trailing one.
pub fn bssfp_map(x: Array<'static>) -> Result<Array<'static>> {
    let x = squeezed(x)?;
    let mut sh = x.shape().to_vec();
    if sh.len() == 2 {
        sh.insert(0, 1);
    }
    sh.push(1);
    x.reshaped(&sh)
}

fn unreadable(path: &str, e: &Error) -> Error {
    Error::Runtime(format!("fmri_dataset: cannot read volume {path}: {e}"))
}

/// Whether `path` is a NIfTI file by its suffix, `.nii` or `.nii.gz` in any case.
pub(super) fn is_nifti(path: &str) -> bool {
    let lower = path.to_lowercase();
    lower.ends_with(".nii") || lower.ends_with(".nii.gz")
}

/// `_read_volume` before its cast: a NIfTI file as stored (its real part, in the reader's Fortran
/// order, so `true`; the owner's `.to(float32)` is the caller's `held_permuted` via float32), an
/// `.npy` file as stored, with the owner's `RuntimeError` on a failed read; any other format is
/// refused by name for plane class `class` (the owner scales it in float64 through `get_fdata`).
pub(super) fn read_volume(path: &str, class: &str) -> Result<(Array<'static>, bool)> {
    if path.ends_with(".npy") {
        return read_file::<Npy>(path)
            .map(|a| (a, false))
            .map_err(|e| unreadable(path, &e));
    }
    if !is_nifti(path) {
        return Err(Refusal::unserved(
            class,
            format!(
                "the volume {path:?} is read by the owner through nibabel's float64 get_fdata, \
                 which the plane does not serve"
            ),
        )
        .into());
    }
    let read = || read_raw(Opened::open(Path::new(path), &Selector::all())?);
    read().map(|a| (a, true)).map_err(|e| unreadable(path, &e))
}

/// One series file as the owner's `(T, H, W, D)` held tensor (`target`: the sibling's wording of a
/// non-4-D refusal).
pub fn series(path: &str, plan: &PrecisionPlan, target: bool) -> Result<Array<'static>> {
    let (a, fortran) = read_volume(path, "FMRIBoldSeriesDataset")?;
    let mut sh = a.shape().to_vec();
    if fortran {
        sh.reverse();
    }
    if sh.len() != 4 {
        return Err(Error::Value(if target {
            format!(
                "FMRIBoldSeriesDataset: sibling target '{path}' is not 4-D (got {}).",
                pyrepr::shape(&sh)
            )
        } else {
            format!(
                "FMRIBoldSeriesDataset expects a 4-D BOLD series, got shape {} from '{path}'. \
                 Use dataset_type='nifti' for 3-D volumes -- it does not claim a temporal axis.",
                pyrepr::shape(&sh)
            )
        }));
    }
    let perm: &[usize] = if fortran {
        &[0, 3, 2, 1]
    } else {
        &[3, 0, 1, 2]
    };
    let to = volume_float(&a, fortran, plan)?;
    held_permuted(a, fortran.then_some(DType::F32), to, perm)
}

/// The dtype `as_float` gives `_read_volume`'s array: float32's for a NIfTI read, else stored's.
pub(super) fn volume_float(a: &Array<'_>, fortran: bool, plan: &PrecisionPlan) -> Result<DType> {
    plan.as_float(if fortran { DType::F32 } else { a.dtype() })
}
