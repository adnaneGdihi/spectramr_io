//! `QuantitativeMapDataset` (`quantitative_dataset.py`), member `maps` of the `volume` kind (old
//! name `quantitative`): per entry the input contrasts (the entry's file, then its `input` links)
//! and the declared maps (links `map:<name>`, in the option `target_maps`' order), each read by
//! path through the plane's one reader of its format (RULING row 33):
//!
//! - a directory: the one DICOM volume it holds, as `dicom_series` reads it
//!   (`universal_dicom::volume`), its affine dropped; a folder of several raises with their names;
//! - NIfTI: `universal_nifti`'s whole-file read (`nifti_volume::volume`), its affine dropped;
//! - `.npy` and `.pt` (one top-level tensor): `as_float`, then a 3-D array gains a leading axis
//!   and a 2-D one a leading and a trailing axis; any other suffix the owner's `ValueError`.
//!
//! `input` is the contrasts concatenated on axis 0 (`sample::concat`, `torch.cat`: ranks and
//! trailing sizes must agree, dtypes are promoted); each map is served under its name as read. The
//! kind's head stages for this member (`specs_files::VOLUME_HEAD`) then min-max scale the maps to
//! [0, 1] when `units` is `normalized` (`UnitRange`; a float16 map is refused here, by name, when it
//! is read) and add `target`, the maps concatenated (`ConcatRole`). Keys: `input`, the stamps
//! (`subject_id`, `file_id`), the maps, `target`.
//!
//! Equivalence: bitwise with the shared readers. Declared moves from the Python owner, none on the
//! live arms but the first:
//! a DICOM directory is (1, x, y, z), as the NIfTI files are, not (1, slice, row, column);
//! a rescaled DICOM series under `header` is held float64, as `dicom_series` holds it; a scaled
//! NIfTI is served in every mode, a 4-D one is `(C, X, Y, Z)` and a 5-D one is refused, as
//! `universal_nifti` reads them. A complex NIfTI stays refused by name (no imaginary part is
//! dropped).

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::nifti_data::Opened;
use super::super::core::npy::Npy;
use super::super::core::reader::Reader;
use super::super::core::refusal::Refusal;
use super::super::core::select::Selector;
use super::super::sample::concat::cat;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Subject};
use super::family::{Family, Key};
use super::held::held;
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::steps::{read_file, read_pt, stamp};
use super::suffix::{is_nifti, suffix};
use super::universal_image::Pick;
use super::{nifti_volume, universal_dicom};
use std::path::Path;

pub struct Quantitative {
    plan: PrecisionPlan,
    maps: Vec<String>,
    normalized: bool,
}

/// `_load_volume`: the volume at `path`, read by the plane's reader of its format.
pub fn volume(path: &str, plan: &PrecisionPlan) -> Result<Array<'static>> {
    if Path::new(path).is_dir() {
        let whole = Pick {
            path,
            volume: None,
            slice: None,
        };
        return Ok(universal_dicom::volume(&whole, plan)?.0);
    }
    if is_nifti(path) {
        let src = Opened::open(Path::new(path), &Selector::all())?;
        if src.header.dtype.is_complex() {
            return Err(Refusal::not_served(
                "QuantitativeMapDataset",
                &format!("the complex NIfTI {path:?}"),
                Some("a quantitative map is real; dropping the imaginary part loses data"),
            )
            .into());
        }
        return Ok(nifti_volume::opened(src, false, plan)?.0);
    }
    let x = if suffix(path) == ".npy" {
        let a = read_file::<Npy>(path)?;
        let to = plan.as_float(a.dtype())?;
        held(a, to)?
    } else if suffix(path) == ".pt" {
        let a = read_pt(path, None)?;
        let to = plan.as_float(a.dtype())?;
        held(a, to)?
    } else {
        return Err(Error::Value(format!(
            "Unsupported quantitative volume format: {path}. Use .nii / .nii.gz / .npy / .pt."
        )));
    };
    let sh = x.shape().to_vec();
    match sh.len() {
        3 => x.reshaped(&[1, sh[0], sh[1], sh[2]]),
        2 => x.reshaped(&[1, sh[0], sh[1], 1]),
        _ => Ok(x),
    }
}

/// `units='normalized'` on a float16 map, refused by name before the head scales it.
fn refuse_half(m: &Array<'static>, path: &str) -> Result<()> {
    if matches!(m.dtype(), DType::F32 | DType::F64) {
        return Ok(());
    }
    let d = m.dtype();
    Err(Refusal::not_served(
        "QuantitativeMapDataset",
        &format!("units='normalized' on the {} map {path:?}", d.name()),
        Some(&format!(
            "torch's {} min-max rounds per operation",
            d.name()
        )),
    )
    .into())
}

impl Family for Quantitative {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let normalized = match o.text("units")? {
            "physical" => false,
            "normalized" => true,
            u => {
                return Err(Error::Value(format!(
                    "QuantitativeMapDataset units={u:?}: the plane serves 'physical' and \
                     'normalized'"
                )));
            }
        };
        let maps = o.texts("target_maps")?;
        if maps.is_empty() {
            return Err(Error::Value(
                "QuantitativeMapDataset requires at least one entry in \
                 quantitative_config.target_maps (e.g. ['t1', 't2', 'pd'])."
                    .into(),
            ));
        }
        Ok(Quantitative {
            plan: o.precision()?,
            maps,
            normalized,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let inputs = std::iter::once(e.path.as_str()).chain(
            e.links
                .iter()
                .filter(|(r, _)| r == "input")
                .map(|(_, p)| p.as_str()),
        );
        let parts = inputs
            .map(|p| volume(p, &self.plan))
            .collect::<Result<Vec<_>>>()?;
        let image = |x: Array<'static>| -> Result<Slot<'static>> {
            Image::new(x, None, Kind::Scalar, Domain::Image).map(Slot::Image)
        };
        let input = match <[_; 1]>::try_from(parts) {
            Ok([one]) => one,
            Err(parts) => cat(&parts.iter().collect::<Vec<_>>())?,
        };
        let mut slots = vec![("input".to_owned(), image(input)?)];
        let mut order = vec!["input".to_owned()];
        stamp(&mut slots, &mut order, &e.meta);
        let mut maps = Vec::with_capacity(self.maps.len());
        for name in &self.maps {
            let path = e
                .link(&format!("map:{name}"))
                .ok_or_else(|| Error::Key(format!("entry {:?} links no map {name:?}", e.path)))?;
            let m = volume(path, &self.plan)?;
            if self.normalized {
                refuse_half(&m, path)?;
            }
            maps.push((name.clone(), m));
        }
        for (name, m) in maps {
            slots.push((name.clone(), image(m)?));
            order.push(name);
        }
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain: Vec::new(),
            notes: Vec::new(),
        })
    }
}
