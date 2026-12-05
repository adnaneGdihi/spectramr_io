//! The item of `UniversalMRIDataset` on its `fastmri_h5` strategy (`FastMRIH5Strategy.load` then
//! `FastMRISubjectBuilder.build`): one entry is one file, or one leading-axis slice of it.
//!
//! - Read: `kspace` through `Hdf5Source` with the entry's slice as the selection, so a slice item
//!   decodes that slice only. A file without `kspace` serves `reconstruction_rss` (else `_esc`) as
//!   an image; neither raises the owner's ValueError. The owner's unconditional target read is
//!   skipped: no item it builds reads it.
//! - Held dtype (`data/precision.py`): complex as `target`, a trailing (re, im) axis as the
//!   complex of `as_float`, other floats as `target`, integers kept.
//! - Layout `_fastmri_to_torchio`: `(H, W)` -> `(1, H, W, 1)`; a slice `(C, H, W)` -> `(C, H, W,
//!   1)`; a volume `(S, H, W)` -> `(1, H, W, S)`; `(S, C, H, W)` -> `(C, H, W, S)`. Phase encode is
//!   the stored last axis, which is dim 2 of the item (dim -1 holds the slices).
//! - Coil modes: `none` and `svd` (chain-owned on k-space) keep the coils; `flatten` stacks
//!   `[Re c0, Im c0, ..]` in `float_dtype`; real data passes every mode unchanged.
//!
//! Equivalence: bitwise (data, dtype, shape, order of keys). Peak memory: the read selection plus
//! one converted copy when a cast, a permute or a flatten applies.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::half::F16;
use super::super::core::hdf5;
use super::super::core::hdf5_source::Hdf5Source;
use super::super::core::reader::Reader;
use super::super::core::select::{Ax, Form, Selector};
use super::super::kernels::math::permute::permute_threads;
use super::super::sample::layout::complex_to_channel_stacked;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::held::{held, held_kspace};
use super::index::Entry;
use super::item::{Item, Link};
use super::spacing::inplane_spacing;
use num_complex::Complex;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoilMode {
    Keep,
    Flatten,
}

impl CoilMode {
    pub fn parse(s: &str) -> Result<CoilMode> {
        match s {
            "none" | "svd" => Ok(CoilMode::Keep),
            "flatten" => Ok(CoilMode::Flatten),
            "rss" | "rss_image" | "magnitude" => Err(Error::Unsupported(format!(
                "coil_processing_mode {s:?} is not ported to the plane yet (planned: FFT + RSS)"
            ))),
            _ => Err(Error::Value(format!(
                "[COIL] Unknown coil_processing_mode: {s}. Valid modes are: 'flatten', 'rss', \
                 'rss_image', 'svd', 'magnitude'."
            ))),
        }
    }
}

fn selector(slice: Option<i64>, key: &str) -> Selector {
    let (items, form, repr) = match slice {
        Some(s) => (vec![Ax::Int(s)], Form::Tuple, format!("({s},)")),
        None => (Vec::new(), Form::None, "None".into()),
    };
    Selector {
        items,
        form,
        repr,
        key: Some(key.into()),
    }
}

/// The dataset `key` (the entry's slice of it) as an owned array, or `None` when absent.
fn read(path: &str, slice: Option<i64>, key: &str) -> Result<Option<Array<'static>>> {
    let src = match Hdf5Source::open(Path::new(path), &selector(slice, key)) {
        Ok(s) => s,
        Err(Error::Key(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let lay = src.layout();
    let mut a = Array::zeros_of(lay.dtype, &lay.shape)?;
    src.read_into(a.bytes_mut()?)?;
    Ok(Some(a))
}

/// `_fastmri_to_torchio`'s `(C, H, W, D)` shape and the permutation that reaches it.
fn tio_plan(shape: &[usize], single_slice: bool) -> Result<([usize; 4], Option<[usize; 4]>)> {
    Ok(match *shape {
        [h, w] => ([1, h, w, 1], None),
        [c, h, w] if single_slice => ([c, h, w, 1], None),
        [s, h, w] => ([1, h, w, s], Some([1, 2, 3, 0])),
        [s, c, h, w] => ([c, h, w, s], Some([1, 2, 3, 0])),
        _ => {
            return Err(Error::Value(format!(
                "a fastMRI array is 2-D to 4-D, got shape {shape:?}"
            )));
        }
    })
}

fn to_tio(a: Array<'static>, single_slice: bool) -> Result<Array<'static>> {
    let (out_shape, perm) = tio_plan(a.shape(), single_slice)?;
    let Some(p) = perm else {
        return a.reshaped(&out_shape);
    };
    // (S, H, W) is moved as (S, 1, H, W) so one 4-D permutation serves both volume layouts.
    let src_shape: Vec<usize> = match *a.shape() {
        [s, h, w] => vec![s, 1, h, w],
        _ => a.shape().to_vec(),
    };
    let mut out = Array::zeros_of(a.dtype(), &out_shape)?;
    macro_rules! go {
        ($T:ty) => {
            permute_threads(a.view::<$T>()?, &src_shape, &p, out.view_mut::<$T>()?, 1)?
        };
    }
    match a.dtype() {
        DType::C64 => go!(Complex<f32>),
        DType::C128 => go!(Complex<f64>),
        DType::F32 => go!(f32),
        DType::F64 => go!(f64),
        DType::F16 => go!(F16),
        DType::I16 => go!(i16),
        DType::U16 => go!(u16),
        DType::I32 => go!(i32),
        DType::U8 => go!(u8),
        d => return Err(Error::Type(format!("cannot serve a {} array", d.name()))),
    }
    Ok(out)
}

fn flatten(a: Array<'static>, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let shape = a.shape().to_vec();
    let mut stacked = shape.clone();
    stacked[0] *= 2;
    let out = match a.dtype() {
        DType::C64 => {
            let mut o = Array::zeros::<f32>(&stacked)?;
            complex_to_channel_stacked(a.view::<Complex<f32>>()?, &shape, 0, o.view_mut()?)?;
            o
        }
        DType::C128 => {
            let mut o = Array::zeros::<f64>(&stacked)?;
            complex_to_channel_stacked(a.view::<Complex<f64>>()?, &shape, 0, o.view_mut()?)?;
            o
        }
        _ => return Ok(a),
    };
    let to = plan.float_dtype(out.dtype());
    held(out, to)
}

fn header_text(path: &str) -> Result<Option<String>> {
    let open = hdf5::open(path)?;
    if let Some(s) = open.string_dataset("ismrmrd_header")? {
        return Ok(Some(s));
    }
    let attrs = open.file_attrs()?;
    Ok(attrs
        .iter()
        .find(|a| a.name == "ismrmrd_header")
        .and_then(|a| a.read_string().ok()))
}

/// The voxel spacing an entry's item is stamped with, from the file header and the array shape
/// (no samples read). A file that cannot be opened derives nothing: its item raises on read.
pub fn derive(path: &str, slice: Option<i64>) -> Vec<(String, Meta)> {
    let shape = ["kspace", "reconstruction_rss", "reconstruction_esc"]
        .iter()
        .find_map(|k| Hdf5Source::open(Path::new(path), &selector(slice, k)).ok())
        .map(|s| s.layout().shape);
    let (Some(mut shape), Ok(Some(xml))) = (shape, header_text(path)) else {
        return Vec::new();
    };
    if shape.len() > 2 && shape.last() == Some(&2) {
        shape.pop();
    }
    let Ok((t, _)) = tio_plan(&shape, slice.is_some()) else {
        return Vec::new();
    };
    inplane_spacing(&xml, t[3], t[1], t[2])
        .map(|[r, c]| {
            let values = vec![r, c];
            let floats = Meta::Floats {
                shape: vec![2],
                values,
                f32: true,
            };
            vec![("voxel_spacing_mm".to_owned(), floats)]
        })
        .unwrap_or_default()
}

/// One item: the subject in the owner's key order, with `input` the primary image and `target`
/// (and, for an image, `kspace`) the same tensor under another image.
pub fn item(e: &Entry, coil: CoilMode, plan: &PrecisionPlan) -> Result<Item> {
    let single = e.slice.is_some();
    let (primary, is_kspace) = match read(&e.path, e.slice, "kspace")? {
        Some(k) => (k, true),
        None => {
            let img = match read(&e.path, e.slice, "reconstruction_rss")? {
                Some(a) => Some(a),
                None => read(&e.path, e.slice, "reconstruction_esc")?,
            };
            let img = img.ok_or_else(|| {
                let header = header_text(&e.path).ok().flatten().is_some();
                let keys = if header {
                    "['metadata', 'header', 'kspace', 'data', 'affine']"
                } else {
                    "['metadata', 'kspace', 'data', 'affine']"
                };
                Error::Value(format!("No valid data found in primary_data. Keys: {keys}"))
            })?;
            let dt = img.dtype();
            (held(img, plan.target(dt))?, false)
        }
    };
    let primary = if is_kspace {
        held_kspace(primary, plan)?
    } else {
        primary
    };
    let mut primary = to_tio(primary, single)?;
    if coil == CoilMode::Flatten {
        primary = flatten(primary, plan)?;
    }
    let domain = if primary.dtype().is_complex() {
        Domain::KSpace
    } else {
        Domain::Image
    };
    let name = if is_kspace { "kspace" } else { "image" };
    let image = Image::new(primary, None, Kind::Scalar, domain)?;
    let scale = Meta::Floats {
        shape: Vec::new(),
        values: vec![1.0],
        f32: true,
    };
    let mut slots = vec![
        ("kspace_scale".to_owned(), Slot::Meta(scale)),
        (name.to_owned(), Slot::Image(image)),
    ];
    let mut links = vec![Link::same("input", name), Link::shared("target", name)];
    if !is_kspace {
        links.insert(0, Link::shared("kspace", name));
    }
    let mut order: Vec<String> = slots.iter().map(|(k, _)| k.clone()).collect();
    order.extend(links.iter().map(|l| l.name.clone()));
    for (k, m) in e.derived.iter().chain(&e.meta) {
        order.push(k.clone());
        slots.push((k.clone(), Slot::Meta(m.clone())));
    }
    Ok(Item {
        subject: Subject::new(slots)?,
        links,
        order,
    })
}
