//! `dicom_series`, the `dicom` route of `UniversalMRIDataset` under its own name (V28): one volume of
//! a DICOM file or series folder, or one slice of it, in the axes and frame every image family
//! serves. The family is `universal_image::DicomSeries`, `universal_nifti`'s over this read.
//!
//! - Array: `(1, X, Y, Z)` = (1, column, row, slice), slices ascending along the slice normal; after
//!   a slice `(1, X, Y, 1)`. The slice is the last axis and only its file is read (`dicom_one.rs`).
//!   Raw samples, or float64 where a slice of the volume is rescaled, held as
//!   `.to(float_dtype(read))`.
//! - Affine: RAS, of the whole volume on a slice too, as `nifti_volume` gives the header's.
//! - Volumes: a folder of several (echoes, b-values, parts, time points, series) needs the entry to
//!   name one; without a name it raises with the names (`dicom_volumes.rs`).
//! - Refused by name: a volume without position, orientation, pixel spacing or (one slice) slice
//!   thickness, since its voxels have no place; colour images, by the reader.
//!
//! Equivalence: bitwise the reader's samples, permuted. Peak memory: the read selection plus
//! one converted copy.

use super::super::core::dicom_geometry::xyz_affine;
use super::super::core::dicom_one;
use super::super::core::dicom_plan::Plan;
use super::super::core::error::Result;
use super::super::core::geometry::Affine;
use super::super::core::reader::Reader;
use super::super::core::refusal::Refusal;
use super::super::sample::Array;
use super::super::sample::precision::PrecisionPlan;
use super::held::held_permuted;
use super::nifti_volume::select;
use super::universal_image::Pick;
use std::path::Path;

const CLASS: &str = "UniversalMRIDataset";

fn decoded(src: Plan) -> Result<Array<'static>> {
    let lay = src.layout();
    let mut raw = Array::zeros_of(lay.dtype, &lay.shape)?;
    src.read_into(raw.bytes_mut()?)?;
    Ok(raw)
}

/// One volume's selection as `(1, X, Y, Z)`, with its RAS affine.
pub(super) fn volume(p: &Pick<'_>, plan: &PrecisionPlan) -> Result<(Array<'static>, Affine)> {
    let src = dicom_one::open(Path::new(p.path), p.volume, p.slice)?;
    let Some(affine) = src.affine else {
        let what = format!(
            "{:?}, a DICOM volume without the position, orientation, pixel spacing or, for one \
             slice, slice thickness that place its voxels,",
            p.path
        );
        return Err(Refusal::not_served(CLASS, &what, None).into());
    };
    let raw = decoded(src)?;
    let (shape, perm) = match *raw.shape() {
        [r, c] => ([1, c, r, 1], vec![1, 0]),
        [s, r, c] => ([1, c, r, s], vec![2, 1, 0]),
        ref s => {
            let what = format!("a DICOM volume of shape {s:?}");
            return Err(Refusal::not_served(CLASS, &what, None).into());
        }
    };
    let to = plan.float_dtype(raw.dtype());
    let out = held_permuted(raw, None, to, &perm)?.reshaped(&shape)?;
    Ok((out, xyz_affine(&affine)))
}

/// The whole of a DICOM folder or file in the reader's order, `(1, slice, row, column)`, for the
/// `quantitative` map directories, which serve no affine.
pub(super) fn image(path: &str, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let raw = decoded(Plan::open(Path::new(path), &select(None))?)?;
    let shape = match *raw.shape() {
        [a, b] => [1, a, b, 1],
        [a, b, c] => [1, a, b, c],
        ref s => {
            let what = format!("a DICOM read of shape {s:?}");
            return Err(Refusal::not_served(CLASS, &what, None).into());
        }
    };
    let (to, perm) = (
        plan.float_dtype(raw.dtype()),
        (0..raw.ndim()).collect::<Vec<_>>(),
    );
    held_permuted(raw, None, to, &perm)?.reshaped(&shape)
}
