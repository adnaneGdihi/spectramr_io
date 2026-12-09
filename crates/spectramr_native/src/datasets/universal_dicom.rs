//! The `dicom` route of `UniversalMRIDataset`: the instantiator builds it with
//! `io_strategy="nifti"`, so `NiftiStrategy.load` reads a DICOM file or series directory through
//! the reader facade (the crate's DICOM reader: raw samples, float64 where a slice is rescaled,
//! slices along the slice normal), holds it as `.to(float_dtype(read))` and lays it out by rank
//! as for NIfTI, without the axis reversal: `(H, W)` -> `(1, H, W, 1)`, `(D, H, W)` ->
//! `(1, D, H, W)`, after a slice `(A, B, C)` -> `(C, A, B, 1)`, `(A, B, C, E)` -> `(E, A, B, C)`.
//! The affine is the reader's (LPS). A file without one (a single slice, a legacy multi-frame
//! file) and a read of 5 or more axes are refused by name; a sliced series is refused by the
//! reader's selector check, as in the owner. Equivalence: bitwise against the owner on the native
//! reader backend for unsliced series.

use super::super::core::dicom_plan::Plan;
use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;
use super::super::core::reader::Reader;
use super::super::core::refusal::Refusal;
use super::super::sample::Array;
use super::super::sample::precision::PrecisionPlan;
use super::family::{Family, Key};
use super::held::held_permuted;
use super::index::Entry;
use super::item::Item;
use super::nifti_volume::UniversalNifti;
use super::nifti_volume::{select, volume as nifti};
use super::options::Options;
use std::path::Path;

/// `dicom_series`: the DICOM branch of `UniversalMRIDataset` under its own name (V28), the item
/// `universal_nifti` serves for a DICOM path. A NIfTI file in its index is refused at build.
pub struct DicomSeries(UniversalNifti);

impl Family for DicomSeries {
    fn parse(o: &Options<'_>) -> Result<Self> {
        UniversalNifti::parse(o).map(DicomSeries)
    }

    fn derive(&self, entries: &mut [Entry]) -> Result<()> {
        let paths = entries
            .iter()
            .flat_map(|e| std::iter::once(&e.path).chain(e.links.iter().map(|(_, p)| p)));
        match paths.into_iter().find(|p| is_nifti(p)) {
            Some(p) => Err(Error::Value(format!(
                "dicom_series reads DICOM files and series; {p:?} is NIfTI (use volume)"
            ))),
            None => Ok(()),
        }
    }

    fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item> {
        self.0.item(i, e, key)
    }
}

/// Whether the universal item reads `path` as NIfTI (else the shell admitted it as DICOM).
fn is_nifti(path: &str) -> bool {
    let lower = path.to_lowercase();
    lower.ends_with(".nii") || lower.ends_with(".nii.gz")
}

/// One file's selection as `NiftiStrategy.load` holds and lays it out, with its affine.
pub(super) fn volume(
    path: &str,
    slice: Option<i64>,
    plan: &PrecisionPlan,
) -> Result<(Array<'static>, Affine)> {
    if is_nifti(path) {
        return nifti(path, slice, plan);
    }
    let src = Plan::open(Path::new(path), &select(slice))?;
    let affine = src.affine.ok_or_else(|| {
        Refusal::unserved(
            "UniversalMRIDataset",
            format!(
                "the DICOM read of {path:?} has no affine (data/datasets/universal_dataset.py \
                 serves it)"
            ),
        )
    })?;
    let lay = src.layout();
    let mut raw = Array::zeros_of(lay.dtype, &lay.shape)?;
    src.read_into(raw.bytes_mut()?)?;
    let (shape, perm): (Vec<usize>, Vec<usize>) = match *lay.shape {
        [a, b] => (vec![1, a, b, 1], vec![0, 1]),
        [a, b, c] if slice.is_none() => (vec![1, a, b, c], vec![0, 1, 2]),
        [a, b, c] => (vec![c, a, b, 1], vec![2, 0, 1]),
        [a, b, c, e] => (vec![e, a, b, c], vec![3, 0, 1, 2]),
        ref s => {
            return Err(Refusal::not_ported(
                "UniversalMRIDataset",
                "universal_dataset.py",
                &format!("a {}-D DICOM read (shape {s:?})", s.len()),
            )
            .into());
        }
    };
    let to = plan.float_dtype(lay.dtype);
    Ok((
        held_permuted(raw, None, to, &perm)?.reshaped(&shape)?,
        affine,
    ))
}
