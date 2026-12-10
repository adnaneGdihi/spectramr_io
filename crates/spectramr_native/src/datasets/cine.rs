//! `CineMRIDataset` (`cine_dataset.py`), member `frames` of the `volume` kind (old name `cine`):
//! `_load_4d_volume` per file, the
//! `total_frames` check on the input, the frame axis moved to the channel slot, and the target the
//! declared `target_source` names (`sibling`: the entry's `target` link, read the same way;
//! `self`: a copy of the input).
//!
//! - NIfTI (`.nii`, `.nii.gz`): `read(path).array.to(float_dtype(stored))`, row 2's
//!   `nifti_volume::read_raw` (a complex file keeps its real part), cast as it is permuted.
//! - `.npy`: `load_tensor_from_file` (a float held as `plan.target`), then `as_float`.
//! - `.pt`: one top-level tensor through `core::pt_read`, then `as_float`.
//! - Any other suffix raises the owner's `ValueError`. Complex `.npy`/`.pt` raises `as_float`'s.
//!
//! Item: `input` `(frames, ...)` and `target` images (identity affines), stamps `frame_order`,
//! `n_frames`, `subject_id`, `file_id` in the owner's order. Equivalence: bitwise (reads, casts,
//! one permutation per image).

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::nifti_data::Opened;
use super::super::core::npy::Npy;
use super::super::core::pt_read::PtTensor;
use super::super::core::reader::Reader;
use super::super::core::select::Selector;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject, pyrepr};
use super::family::{Family, Key};
use super::held::as_float;
use super::held::{held, held_permuted};
use super::index::Entry;
use super::item::Item;
use super::nifti_volume::read_raw;
use super::options::Options;
use super::steps::{read_file, stamp};
use std::path::Path;

pub struct Cine {
    plan: PrecisionPlan,
    frame_axis: usize,
    total_frames: Option<i64>,
    /// `target_source == "sibling"`; `self` otherwise.
    sibling: bool,
}

/// `"".join(Path(path).suffixes).lower()`.
pub(super) fn suffixes(path: &str) -> String {
    let name = Path::new(path)
        .file_name()
        .map_or(String::new(), |n| n.to_string_lossy().into_owned());
    if name.ends_with('.') {
        return String::new();
    }
    let bare = name.trim_start_matches('.');
    bare.find('.')
        .map_or(String::new(), |at| bare[at..].to_lowercase())
}

/// `_load_4d_volume`: the array, whether its axes are reversed (a NIfTI read) and its held dtype
/// (a NIfTI read is cast on its way to the channel slot, the others are held here).
fn load(path: &str, plan: &PrecisionPlan) -> Result<(Array<'static>, bool, DType)> {
    let suffix = suffixes(path);
    let (a, fortran) = if suffix.ends_with(".nii") || suffix.ends_with(".nii.gz") {
        let src = Opened::open(Path::new(path), &Selector::all())?;
        let to = plan.float_dtype(src.layout().dtype);
        let a = read_raw(src)?;
        return Ok((rank4(a, path, true)?, true, to));
    } else if suffix.ends_with(".npy") {
        let a = read_file::<Npy>(path)?;
        let dt = a.dtype();
        let a = if matches!(dt, DType::F16 | DType::F32 | DType::F64) {
            held(a, plan.target(dt))?
        } else {
            a
        };
        (as_float(a, plan)?, false)
    } else if suffix.ends_with(".pt") {
        (as_float(read_file::<PtTensor>(path)?, plan)?, false)
    } else {
        return Err(Error::Value(format!(
            "Unsupported cine format: {path}. Use .nii / .nii.gz / .npy / .pt."
        )));
    };
    let dt = a.dtype();
    Ok((rank4(a, path, fortran)?, fortran, dt))
}

/// `a`, or the owner's error when it is not 4-D.
fn rank4(a: Array<'static>, path: &str, fortran: bool) -> Result<Array<'static>> {
    let mut sh = a.shape().to_vec();
    if fortran {
        sh.reverse();
    }
    if sh.len() != 4 {
        return Err(Error::Value(format!(
            "Expected 4D cine volume from {path}, got {}D (shape={}).",
            sh.len(),
            pyrepr::shape(&sh)
        )));
    }
    Ok(a)
}

impl Cine {
    /// `a` held as `to`, in the owner's axis order, frames first (`_frame_axis_to_channel`).
    fn to_channel(&self, a: Array<'static>, fortran: bool, to: DType) -> Result<Array<'static>> {
        let fa = self.frame_axis;
        let order: Vec<usize> = std::iter::once(fa)
            .chain((0..4).filter(|&i| i != fa))
            .collect();
        let perm: Vec<usize> = order
            .iter()
            .map(|&d| if fortran { 3 - d } else { d })
            .collect();
        held_permuted(a, None, to, &perm)
    }
}

impl Family for Cine {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let fa = o.int("frame_axis")?;
        if !(0..=3).contains(&fa) {
            return Err(Error::Value(format!(
                "frame_axis must be in [0, 3]; got {fa}."
            )));
        }
        let sibling = match o.text("target_source")? {
            "sibling" => true,
            "self" => false,
            s => {
                return Err(Error::Value(format!(
                    "CineMRIDataset target_source={s:?}: the plane serves 'sibling' and 'self'"
                )));
            }
        };
        Ok(Cine {
            plan: o.precision()?,
            frame_axis: fa as usize,
            total_frames: o.maybe_int("total_frames")?,
            sibling,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let (raw, fortran, to) = load(&e.path, &self.plan)?;
        if let Some(want) = self.total_frames {
            let at = if fortran {
                3 - self.frame_axis
            } else {
                self.frame_axis
            };
            let got = raw.shape()[at];
            if got as i64 != want {
                return Err(Error::Value(format!(
                    "Cine volume {} has {got} frames along axis {}, but \
                     temporal.total_frames={want}. Set temporal.total_frames=null to allow \
                     heterogeneous-frame-count cohorts.",
                    e.path, self.frame_axis
                )));
            }
        }
        let input = self.to_channel(raw, fortran, to)?;
        let frames = input.shape()[0];
        let target = if self.sibling {
            let path = e.link("target").ok_or_else(|| {
                Error::Value(format!(
                    "temporal.target_source='sibling' but the index record for {} carries no \
                     'target_path'. build_cine_index raises on a missing sibling, so an index \
                     built any other way is the likely source.",
                    pyrepr::string(&e.path)
                ))
            })?;
            let (t, f, to) = load(path, &self.plan)?;
            self.to_channel(t, f, to)?
        } else {
            let mut copy = Array::zeros_of(input.dtype(), input.shape())?;
            copy.bytes_mut()?.copy_from_slice(input.bytes());
            copy
        };
        let image = |x: Array<'static>| -> Result<Slot<'static>> {
            Image::new(x, None, Kind::Scalar, Domain::Image).map(Slot::Image)
        };
        let order_list = (0..frames as i64).map(Meta::Int).collect();
        let mut slots = vec![
            ("input".to_owned(), image(input)?),
            ("frame_order".to_owned(), Slot::Meta(Meta::List(order_list))),
            ("n_frames".to_owned(), Slot::Meta(Meta::Int(frames as i64))),
        ];
        let mut order: Vec<String> = slots.iter().map(|(k, _)| k.clone()).collect();
        stamp(&mut slots, &mut order, &e.meta);
        slots.push(("target".to_owned(), image(target)?));
        order.push("target".to_owned());
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain: ["frame_order", "n_frames"].map(String::from).to_vec(),
            notes: Vec::new(),
        })
    }
}
