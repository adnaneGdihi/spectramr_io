//! `FMRIVolumeDataset` (`fmri_volume_dataset.py`, family `fmri_volume`): each file read by row 11's
//! `_read_volume` (`nifti_shapes::read_volume`: a NIfTI file `.to(float32)`, an `.npy` file as
//! stored), then `_center_fit` to `target_shape` when given, then `as_float`; a 4-D array is served
//! `permute(3, 0, 1, 2)` (the owner's `squeeze(-1).unsqueeze(0)` for a trailing size of one is the
//! same tensor), any other rank as it is. The item is the owner's plain dict: `image` (a tensor),
//! then the entry's stamps (`source_path`, `tr`, `phase_encode_axis`).
//!
//! `_center_fit` puts the odd voxel after the kept window on both crop and pad (start
//! `(src - dst) // 2`, pad `(dst - src) // 2`), not `CropOrPad`'s before it, so its per-axis maps
//! are built here and run through `kernels::math::gather`. The fit runs after the cast: a cast is
//! elementwise and maps zero to `+0`, so the bytes are the owner's fit-then-cast.
//!
//! Equivalence: bitwise (a read, a crop or pad, a cast and a permutation); the owner's `image` is
//! a non-contiguous view, the plane's is contiguous.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::kernels::math::gather::{FILL, gather_threads};
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Entry as Slot, Subject};
use super::coil::as_float;
use super::family::{Family, Key};
use super::index::Entry;
use super::item::Item;
use super::nifti_shapes::{permuted, read_volume};
use super::options::Options;
use super::steps::stamp;

pub struct FmriVolume {
    plan: PrecisionPlan,
    /// `target_shape` in the owner's axis order, when given.
    fit: Option<Vec<usize>>,
}

/// The map of one axis of `_center_fit`: source index per output index, or `FILL`.
fn fit_map(src: usize, dst: usize) -> Vec<isize> {
    if src >= dst {
        let start = (src - dst) / 2;
        (0..dst).map(|j| (start + j) as isize).collect()
    } else {
        let pad = (dst - src) / 2;
        (0..dst)
            .map(|j| match j.checked_sub(pad) {
                Some(k) if k < src => k as isize,
                _ => FILL,
            })
            .collect()
    }
}

/// `x` fitted to `shape` along each axis (zeros where padded), on one thread.
fn center_fit(x: &Array<'static>, shape: &[usize]) -> Result<Array<'static>> {
    let maps: Vec<Vec<isize>> = x
        .shape()
        .iter()
        .zip(shape)
        .map(|(&s, &d)| fit_map(s, d))
        .collect();
    let mut out = Array::zeros_of(x.dtype(), shape)?;
    macro_rules! go {
        ($T:ty, $zero:expr) => {
            gather_threads(
                x.view::<$T>()?,
                x.shape(),
                &maps,
                $zero,
                out.view_mut::<$T>()?,
                1,
            )?
        };
    }
    match x.dtype() {
        DType::F16 => go!(F16, F16::ZERO),
        DType::F32 => go!(f32, 0.0),
        DType::F64 => go!(f64, 0.0),
        d => {
            return Err(Error::Type(format!(
                "FMRIVolumeDataset fits no {} array",
                d.name()
            )));
        }
    }
    Ok(out)
}

impl FmriVolume {
    /// The owner's `image` tensor of the file at `path`.
    pub fn image(&self, path: &str) -> Result<Array<'static>> {
        let (a, fortran) = read_volume(path, "FMRIVolumeDataset")?;
        let mut x = as_float(a, &self.plan)?;
        let n = x.ndim();
        if let Some(fit) = &self.fit {
            if n != 4 {
                return Err(Error::Unsupported(format!(
                    "plane FMRIVolumeDataset: target_shape on a {n}-D volume ({path:?}) is not \
                     served (the owner's _center_fit broadcasts it or raises); see the port \
                     table in native/README.md."
                )));
            }
            let mut shape = fit.clone();
            if fortran {
                shape.reverse();
            }
            x = center_fit(&x, &shape)?;
        }
        let sh = x.shape().to_vec();
        match (n, fortran) {
            (4, true) => permuted(&x, &[0, 3, 2, 1], &[sh[0], sh[3], sh[2], sh[1]]),
            (4, false) => permuted(&x, &[3, 0, 1, 2], &[sh[3], sh[0], sh[1], sh[2]]),
            (_, true) => {
                let perm: Vec<usize> = (0..n).rev().collect();
                let rev: Vec<usize> = sh.iter().rev().copied().collect();
                permuted(&x, &perm, &rev)
            }
            (_, false) => Ok(x),
        }
    }
}

impl Family for FmriVolume {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let fit = if o.given("target_shape") {
            let v = o.ints("target_shape")?;
            if v.len() != 4 || v.iter().any(|&d| d < 0) {
                return Err(Error::Value(format!(
                    "FMRIVolumeDataset target_shape must be four sizes >= 0 (T, H, W, D), got \
                     {v:?}"
                )));
            }
            Some(v.into_iter().map(|d| d as usize).collect())
        } else {
            None
        };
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
        Ok(Item {
            subject: Subject::fields(slots),
            links: Vec::new(),
            order,
            plain: ["tr", "phase_encode_axis"].map(String::from).to_vec(),
            notes: Vec::new(),
        })
    }
}
