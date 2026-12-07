//! `QuantitativeMapDataset` (`quantitative_dataset.py`, family `quantitative`): per entry the input
//! contrasts (the entry's file, then its `input` links) and the declared maps (links `map:<name>`,
//! in the option `target_maps`' order), each read as `_load_volume` reads it:
//!
//! - a directory: the crate's DICOM reader (`DicomStrategy.load` on the native route: rescaled in
//!   `float_plan(int16)`'s compute float, `.to(held)`, a leading axis);
//! - NIfTI: `get_fdata()` then `.to(float_dtype(stored))`, as the stored samples cast through
//!   float64 (row 2's `read_raw`, one `held_permuted` pass from the reader's reversed axes). A
//!   scaled file is scaled by the reader in float32, so it is served only where the held dtype is
//!   float32; a complex file is refused (nibabel's `get_fdata` refuses it);
//! - `.npy` and `.pt` (one top-level tensor): `as_float`; any other suffix the owner's `ValueError`.
//!
//! A 3-D volume gains a leading axis, a 2-D one a leading and a trailing axis. `input` is the
//! contrasts concatenated on axis 0 (`torch.cat`: ranks and trailing sizes must agree, dtypes are
//! promoted); each map is served under its name, min-max scaled to [0, 1] first when `units` is
//! `normalized` (`kernels::norm::minmax`; a float16 map is refused by name); `target` is the maps
//! concatenated. Keys: `input`, the stamps (`subject_id`, `file_id`), the maps, `target`.
//!
//! Equivalence: bitwise (reads, casts, permutations, concatenations, the min-max map). DICOM
//! slices are ordered along the slice normal, as the owner's native route orders them.

use super::super::core::dicom_plan::{Float, Plan as Dicom};
use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::nifti_data::Opened;
use super::super::core::npy::Npy;
use super::super::core::reader::Reader;
use super::super::core::select::Selector;
use super::super::kernels::math::stack::concat_rows;
use super::super::kernels::norm::minmax;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Subject};
use super::cine::suffixes;
use super::family::{Family, Key};
use super::held::{held, held_permuted};
use super::index::Entry;
use super::item::Item;
use super::nifti_volume::read_raw;
use super::options::Options;
use super::steps::{read_file, read_pt, stamp};
use std::path::Path;

pub struct Quantitative {
    plan: PrecisionPlan,
    maps: Vec<String>,
    normalized: bool,
}

/// `DicomStrategy.load(dir)["data"]` on the native route, then `as_float`.
fn dicom(path: &str, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let to = plan.float_dtype(DType::I16);
    let compute = if to == DType::F64 {
        Float::F64
    } else {
        Float::F32
    };
    let src = Dicom::open_as(Path::new(path), &Selector::all(), Some(compute))?;
    let lay = src.layout();
    let mut a = Array::zeros_of(lay.dtype, &lay.shape)?;
    src.read_into(a.bytes_mut()?)?;
    let a = held(a, to)?;
    let a = held(a, plan.as_float(to)?)?;
    let mut shape = vec![1];
    shape.extend_from_slice(a.shape());
    a.reshaped(&shape)
}

/// `torch.as_tensor(img.get_fdata()).to(float_dtype(stored))`.
fn nifti(path: &str, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let src = Opened::open(Path::new(path), &Selector::all())?;
    let stored = src.header.dtype;
    if stored.is_complex() {
        return Err(Error::Type(format!(
            "QuantitativeMapDataset: {path} holds {} samples; nibabel's get_fdata reads no \
             complex image",
            stored.name()
        )));
    }
    let to = plan.float_dtype(stored);
    if src.scaling.is_some() && to != DType::F32 {
        return Err(Error::Unsupported(format!(
            "plane QuantitativeMapDataset: the scaled NIfTI {path:?} held as {} is not served \
             (the owner scales in float64, the reader in float32); see the port table in \
             native/README.md.",
            to.name()
        )));
    }
    let a = read_raw(src)?;
    let perm: Vec<usize> = (0..a.ndim()).rev().collect();
    held_permuted(a, Some(DType::F64), to, &perm)
}

/// `_load_volume`: the volume at `path`, a 2-D or 3-D one given the owner's leading axes.
pub fn volume(path: &str, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let x = if Path::new(path).is_dir() {
        dicom(path, plan)?
    } else {
        let suffix = suffixes(path);
        if suffix.ends_with(".nii") || suffix.ends_with(".nii.gz") {
            nifti(path, plan)?
        } else if suffix.ends_with(".npy") {
            let a = read_file::<Npy>(path)?;
            let to = plan.as_float(a.dtype())?;
            held(a, to)?
        } else if suffix.ends_with(".pt") {
            let a = read_pt(path, None)?;
            let to = plan.as_float(a.dtype())?;
            held(a, to)?
        } else {
            return Err(Error::Value(format!(
                "Unsupported quantitative volume format: {path}. Use .nii / .nii.gz / .npy / .pt."
            )));
        }
    };
    let sh = x.shape().to_vec();
    match sh.len() {
        3 => x.reshaped(&[1, sh[0], sh[1], sh[2]]),
        2 => x.reshaped(&[1, sh[0], sh[1], 1]),
        _ => Ok(x),
    }
}

/// The wider of two float dtypes (`torch.cat`'s promotion of float16/32/64).
fn wider(a: DType, b: DType) -> DType {
    let rank = |d: DType| {
        [DType::F16, DType::F32, DType::F64]
            .iter()
            .position(|&x| x == d)
    };
    if rank(b) > rank(a) { b } else { a }
}

/// `torch.cat(parts, dim=0)` into a new array, with torch's checks and float promotion.
pub fn cat(parts: &[&Array<'static>]) -> Result<Array<'static>> {
    let first = parts[0].shape();
    for (k, p) in parts.iter().enumerate().skip(1) {
        let s = p.shape();
        if s.len() != first.len() {
            return Err(Error::Runtime(format!(
                "Tensors must have same number of dimensions: got {} and {}",
                first.len(),
                s.len()
            )));
        }
        if let Some(d) = (1..s.len()).find(|&d| s[d] != first[d]) {
            return Err(Error::Runtime(format!(
                "Sizes of tensors must match except in dimension 0. Expected size {} but got \
                 size {} for tensor number {k} in the list.",
                first[d], s[d]
            )));
        }
    }
    if first.is_empty() {
        return Err(Error::Runtime(
            "zero-dimensional tensor (at position 0) cannot be concatenated".into(),
        ));
    }
    let to = parts
        .iter()
        .map(|p| p.dtype())
        .fold(parts[0].dtype(), wider);
    // A part of a narrower dtype is cast first (exactly: float16 -> 32 -> 64 is lossless).
    let widened = parts
        .iter()
        .filter(|p| p.dtype() != to)
        .map(|p| {
            let mut c = Array::zeros_of(p.dtype(), p.shape())?;
            c.bytes_mut()?.copy_from_slice(p.bytes());
            held(c, to)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut wide = widened.iter();
    let bytes = parts
        .iter()
        .map(|p| match p.dtype() == to {
            true => Ok(p.bytes()),
            false => wide
                .next()
                .map(Array::bytes)
                .ok_or_else(|| Error::Runtime("internal: a widened part is missing".into())),
        })
        .collect::<Result<Vec<&[u8]>>>()?;
    let mut shape = first.to_vec();
    shape[0] = parts.iter().map(|p| p.shape()[0]).sum();
    let mut out = Array::zeros_of(to, &shape)?;
    concat_rows(&bytes, 1, out.bytes_mut()?)?;
    Ok(out)
}

/// `normalize_minmax(x, (0, 1), eps=1e-9)[0]`.
fn unit_range(x: Array<'static>, path: &str) -> Result<Array<'static>> {
    let t = 1;
    let mut out = Array::zeros_of(x.dtype(), x.shape())?;
    match x.dtype() {
        DType::F32 => {
            minmax(x.view::<f32>()?, (0.0, 1.0), 1e-9, out.view_mut()?, t)?;
        }
        DType::F64 => {
            minmax(x.view::<f64>()?, (0.0, 1.0), 1e-9, out.view_mut()?, t)?;
        }
        d => {
            return Err(Error::Unsupported(format!(
                "plane QuantitativeMapDataset: units='normalized' on the {} map {path:?} is not \
                 served (torch's {} min-max rounds per operation); see the port table in \
                 native/README.md.",
                d.name(),
                d.name()
            )));
        }
    };
    Ok(out)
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
            let mut m = volume(path, &self.plan)?;
            if self.normalized {
                m = unit_range(m, path)?;
            }
            maps.push((name.clone(), m));
        }
        let target = cat(&maps.iter().map(|(_, m)| m).collect::<Vec<_>>())?;
        for (name, m) in maps {
            slots.push((name.clone(), image(m)?));
            order.push(name);
        }
        slots.push(("target".to_owned(), image(target)?));
        order.push("target".to_owned());
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain: Vec::new(),
            notes: Vec::new(),
        })
    }
}
