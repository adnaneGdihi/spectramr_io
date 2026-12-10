//! `FMRIVolumeDataset` (`fmri_volume_dataset.py`), member `fmri` of the `volume` kind (old name
//! `fmri_volume`): each file read by row 11's
//! `_read_volume` (`nifti_shapes::read_volume`: a NIfTI file `.to(float32)`, an `.npy` file as
//! stored), then `_center_fit` to `target_shape` when given, then `as_float`; a 4-D array is served
//! `permute(3, 0, 1, 2)` (the owner's `squeeze(-1).unsqueeze(0)` for a trailing size of one is the
//! same tensor), any other rank as it is. The item is the owner's plain dict: `image` (a tensor),
//! then the entry's stamps (`source_path`, `tr`, `phase_encode_axis`).
//!
//! `_center_fit` is not done here: the kind declares `CentredFit` as this member's head stage
//! (`specs_files::VOLUME_HEAD`), which the item path runs on the served `image`. The
//! fit is per axis, so fitting the frames-first array to the permuted `target_shape` is the
//! owner's fit before the permutation, and it runs after the cast: a cast is elementwise and maps
//! zero to `+0`, so the bytes are the owner's fit-then-cast. The stage owns the check of the
//! `target_shape` sizes; the source keeps refusing a `target_shape` on a volume of another rank.
//!
//! `CorticalSurfaceDataset` (`cortical_surface_dataset.py`) is this family over the owner's
//! default options with a `grid` link: the `.npy` flattening grid companion, read `.astype(float32)`
//! and served after the stamps as `_cortex_flatten_grid_override` (its shell refuses the GIFTI,
//! CIFTI and FreeSurfer companions, which have no Rust reader).
//!
//! Equivalence: bitwise (a read, a crop or pad, a cast and a permutation); the owner's `image` is
//! a non-contiguous view, the plane's is contiguous.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::npy::Npy;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Entry as Slot, Subject};
use super::family::{Family, Key};
use super::held::{held, held_permuted};
use super::index::Entry;
use super::item::Item;
use super::nifti_shapes::{read_volume, volume_float};
use super::options::Options;
use super::steps::{read_file, stamp};

/// The served axes of a C-order 4-D volume, frames first: the family's permutation and the
/// `order` its `CentredFit` head fits through.
pub const FRAMES_FIRST: &[i64] = &[3, 0, 1, 2];

pub struct FmriVolume {
    plan: PrecisionPlan,
    /// Whether `target_shape` is given (its head stage fits the item).
    fit: bool,
}

impl FmriVolume {
    /// The owner's `image` tensor of the file at `path`.
    pub fn image(&self, path: &str) -> Result<Array<'static>> {
        let (a, fortran) = read_volume(path, "FMRIVolumeDataset")?;
        let to = volume_float(&a, fortran, &self.plan)?;
        let via = fortran.then_some(DType::F32);
        let n = a.ndim();
        let perm: Vec<usize> = match (n, fortran) {
            (4, true) => vec![0, 3, 2, 1],
            (4, false) => FRAMES_FIRST.iter().map(|&a| a as usize).collect(),
            (_, true) => (0..n).rev().collect(),
            (_, false) => (0..n).collect(),
        };
        if self.fit && n != 4 {
            return Err(Error::Unsupported(format!(
                "plane FMRIVolumeDataset: target_shape on a {n}-D volume ({path:?}) is not \
                 served (the owner's _center_fit broadcasts it or raises); see the port \
                 table in native/README.md."
            )));
        }
        held_permuted(a, via, to, &perm)
    }
}

impl Family for FmriVolume {
    fn parse(o: &Options<'_>) -> Result<Self> {
        // The head stage validates the sizes it fits to; the family only marks the option read.
        let fit = o.given("target_shape");
        if fit {
            o.ints("target_shape")?;
        }
        Ok(FmriVolume {
            plan: o.precision()?,
            fit,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let data = self.image(&e.path)?;
        let mut slots = vec![("image".to_owned(), Slot::Array { data, bool: false })];
        let mut order = vec!["image".to_owned()];
        stamp(&mut slots, &mut order, &e.meta);
        if let Some(grid) = e.link("grid") {
            let data = read_file::<Npy>(grid)
                .and_then(|a| held(a, DType::F32))
                .map_err(|err| {
                    Error::Io(format!(
                        "cortical surface: npy read failed for {grid}: {err}"
                    ))
                })?;
            let key = "_cortex_flatten_grid_override".to_owned();
            slots.push((key.clone(), Slot::Array { data, bool: false }));
            order.push(key);
        }
        Ok(Item {
            subject: Subject::fields(slots),
            links: Vec::new(),
            order,
            plain: ["tr", "phase_encode_axis"].map(String::from).to_vec(),
            notes: Vec::new(),
        })
    }
}
