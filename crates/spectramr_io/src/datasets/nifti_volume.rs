//! The NIfTI read of `NiftiStrategy.load`, as `UniversalMRIDataset` holds it on its `nifti` and
//! `nifti_paired` routes (its item is `universal_image::item`).
//!
//! - Read: the NIfTI reader (`core::nifti_source`) with the entry's slice as `(Ellipsis, k)` on
//!   the last on-disk axis of a 2-D or 3-D file, and as `(:, :, k)` (depth, axis 2) on a 4-D one,
//!   the axis `header_depth` counts windows on; a paired entry reads its `target` link with the
//!   same selection.
//! - Held dtype: `.to(float_dtype(stored))`; a complex file keeps its real part, as torch's
//!   complex-to-real cast does (the owner's, reproduced).
//! - Layout, the owner's: `(X, Y)` -> `(1, X, Y, 1)`; `(X, Y, Z)` -> `(1, X, Y, Z)`, or after a
//!   slice `(X, Y, C)` -> `(C, X, Y, 1)`; `(X, Y, Z, C)` -> `(C, X, Y, Z)`. A slice of a 4-D file
//!   indexes depth `Z`, not its last axis `C`, and keeps every channel: `(C, X, Y, 1)`. Rank 5
//!   and above is refused by name.
//! - Affine: the header's.
//!
//! `BidsPairedDataset` (family `bids_paired`) and `FieldRefDataset` (`field_ref`) read the same
//! way, whole, with the identity affine on every image (the owners pass none);
//! `OracleBssfpDataset` and `FMRIBoldSeriesDataset` are the same family in their own shapes
//! (`nifti_shapes`).
//!
//! Equivalence: bitwise (a read, a cast and a permutation). Peak memory: the read selection plus
//! one converted copy per image.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;
use super::super::core::half::F16;
use super::super::core::nifti_data::Opened;
use super::super::core::reader::Reader;
use super::super::core::refusal::Refusal;
use super::super::core::select::{Ax, Form, Selector};
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::family::{Family, Key};
use super::held::held_permuted;
use super::index::Entry;
use super::item::Item;
use super::nifti_shapes::{Shape, bssfp_map, bssfp_stack, series};
use super::options::Options;
use super::steps::stamp;
use std::path::Path;

pub(super) fn select(slice: Option<i64>) -> Selector {
    let (items, form, repr) = match slice {
        Some(k) => (
            vec![Ax::Ellipsis, Ax::Int(k)],
            Form::Tuple,
            format!("(Ellipsis, {k})"),
        ),
        None => (Vec::new(), Form::None, "None".into()),
    };
    Selector {
        items,
        form,
        repr,
        key: None,
    }
}

/// The selector of a slice `k` of a file with `rank` on-disk axes: `(:, :, k)` on a 4-D file, whose
/// last axis is channels, else `(Ellipsis, k)`; no slice is the whole file.
pub(super) fn select_ranked(slice: Option<i64>, rank: usize) -> Selector {
    match slice {
        Some(k) if rank == 4 => Selector {
            items: vec![
                Ax::Slice(None, None, None),
                Ax::Slice(None, None, None),
                Ax::Int(k),
            ],
            form: Form::Tuple,
            repr: format!("(:, :, {k})"),
            key: None,
        },
        _ => select(slice),
    }
}

/// Open `path` with the entry's slice, reading the rank from the header first so a slice of a
/// 4-D file lands on depth.
fn open_sliced(path: &str, slice: Option<i64>) -> Result<Opened> {
    let Some(k) = slice else {
        return Opened::open(Path::new(path), &select(None));
    };
    let dims = Opened::open(Path::new(path), &Selector::all())?.header.dims;
    if dims.len() > 4 {
        layout(&dims, true)?; // refuses rank 5 and above by name; a sliced read would drop an axis
    }
    Opened::open(Path::new(path), &select_ranked(Some(k), dims.len()))
}

/// The real part of a complex array (torch's complex-to-real cast); a real array as it is.
pub(super) fn real_part(a: Array<'static>) -> Result<Array<'static>> {
    let (part, to) = match a.dtype() {
        DType::C64 => (4, DType::F32),
        DType::C128 => (8, DType::F64),
        _ => return Ok(a),
    };
    let mut out = Array::zeros_of(to, a.shape())?;
    for (o, c) in out
        .bytes_mut()?
        .chunks_exact_mut(part)
        .zip(a.bytes().chunks_exact(2 * part))
    {
        o.copy_from_slice(&c[..part]);
    }
    Ok(out)
}

/// The opened selection as stored (a complex file's real part, torch's cast to real), its axes in
/// the reverse of the on-disk order (the reader's Fortran layout read as C order).
pub(super) fn read_raw(src: Opened) -> Result<Array<'static>> {
    let lay = src.layout();
    let rev: Vec<usize> = lay.shape.iter().rev().copied().collect();
    let mut raw = Array::zeros_of(lay.dtype, &rev)?;
    src.read_into(raw.bytes_mut()?)?;
    real_part(raw)
}

/// The owner's `(C, X, Y, D)` shape and the permutation of the reversed on-disk axes reaching it.
fn layout(disk: &[usize], sliced: bool) -> Result<([usize; 4], Vec<usize>)> {
    Ok(match *disk {
        [x, y] => ([1, x, y, 1], vec![1, 0]),
        [x, y, z] if !sliced => ([1, x, y, z], vec![2, 1, 0]),
        [x, y, c] => ([c, x, y, 1], vec![0, 2, 1]),
        [x, y, z, c] => ([c, x, y, z], vec![0, 3, 2, 1]),
        [_] => {
            return Err(Error::Value(format!(
                "a NIfTI read of shape {disk:?} is not an image of 2 to 4 axes"
            )));
        }
        _ => {
            return Err(Refusal::unserved(
                "UniversalMRIDataset",
                format!(
                    "a {}-D NIfTI read (shape {disk:?}) is not ported yet \
                     (data/datasets/universal_dataset.py serves its first row)",
                    disk.len()
                ),
            )
            .into());
        }
    })
}

/// One file's selection as the owner's held, laid-out tensor, with the header affine.
pub(super) fn volume(
    path: &str,
    slice: Option<i64>,
    plan: &PrecisionPlan,
) -> Result<(Array<'static>, Affine)> {
    opened(open_sliced(path, slice)?, slice.is_some(), plan)
}

/// `volume` of a file already opened with its selection (`sliced`: the selection takes a slice).
pub(super) fn opened(
    src: Opened,
    sliced: bool,
    plan: &PrecisionPlan,
) -> Result<(Array<'static>, Affine)> {
    let affine = src.header.affine()?;
    let lay = src.layout();
    let (shape, perm) = layout(&lay.shape, sliced)?;
    let to = plan.float_dtype(lay.dtype);
    let out = held_permuted(read_raw(src)?, None, to, &perm)?.reshaped(&shape)?;
    Ok((out, affine))
}

/// `BidsPairedDataset`, `FieldRefDataset`, `OracleBssfpDataset`, `FMRIBoldSeriesDataset`: whole
/// NIfTI images with the identity affine, `input` the entry's file, then each link as the image of
/// its role in link order; without a `target` link the target is a copy of the input
/// (`anatomy.clone()`). The `volume` kind's `layout` picks the owner's image shape
/// (`nifti_shapes::Shape`).
pub struct NiftiImages {
    plan: PrecisionPlan,
    shape: Shape,
    /// `Some(skip_nan_samples)` for the contrast-aware owner.
    contrast: Option<bool>,
}

impl NiftiImages {
    /// `NiftiStrategy.load`'s whole-file images, as `ContrastAwareSubjectBuilder` reads them.
    pub(super) fn volumes(plan: PrecisionPlan) -> Self {
        NiftiImages {
            plan,
            shape: Shape::Volume,
            contrast: None,
        }
    }

    /// One file as the owner of this family reads it; `role` is `input` or a link's role.
    pub(super) fn read(&self, path: &str, role: &str) -> Result<Array<'static>> {
        let whole = || volume(path, None, &self.plan).map(|(x, _)| x);
        match self.shape {
            // These owners hand a 5-D read to the image constructor, which raises ValueError.
            Shape::Volume => match whole() {
                Err(Error::Unsupported(_)) => Err(Error::Value(format!(
                    "{path}: a NIfTI read of 5 or more axes is not a (C, X, Y, Z) image"
                ))),
                r => r,
            },
            Shape::Bssfp if role == "input" => bssfp_stack(whole()?),
            Shape::Bssfp => bssfp_map(whole()?),
            Shape::Series => series(path, &self.plan, role == "target"),
        }
    }
}

/// The NaN share of a float array in percent, `None` without NaN (integers have none).
fn nan_percent(a: &Array<'_>) -> Result<Option<f64>> {
    let n = nan_count(a)?;
    Ok((n > 0).then(|| 100.0 * n as f64 / a.shape().iter().product::<usize>() as f64))
}

/// The NaN elements of a float array (integers have none).
pub(super) fn nan_count(a: &Array<'_>) -> Result<usize> {
    Ok(match a.dtype() {
        DType::F32 => a.view::<f32>()?.iter().filter(|v| v.is_nan()).count(),
        DType::F64 => a.view::<f64>()?.iter().filter(|v| v.is_nan()).count(),
        DType::F16 => a
            .view::<F16>()?
            .iter()
            .filter(|v| v.to_f32().is_nan())
            .count(),
        _ => 0,
    })
}

impl NiftiImages {
    fn contrast_item(&self, e: &Entry, skip: bool) -> Result<Item> {
        let image = |x: Array<'static>| -> Result<Slot<'static>> {
            Image::new(x, None, Kind::Scalar, Domain::Image).map(Slot::Image)
        };
        let input = self.read(&e.path, "input")?;
        let target = match e.links.iter().find(|(r, _)| r == "target") {
            Some((_, p)) => Some((p, self.read(p, "target")?)),
            None => None,
        };
        let mut notes = Vec::new();
        if skip {
            let nan = match nan_percent(&input)? {
                Some(p) => Some(("input", p, &e.path)),
                None => match &target {
                    Some((path, t)) => nan_percent(t)?.map(|p| ("target", p, *path)),
                    None => None,
                },
            };
            if let Some((role, p, path)) = nan {
                notes.push(format!("has NaN in {role} ({p:.2}%). File: {path}"));
            }
        }
        let mut meta = e.meta.iter();
        let mut slots = vec![("input".to_owned(), image(input)?)];
        let mut order = vec!["input".to_owned()];
        stamp(&mut slots, &mut order, meta.by_ref().take(3));
        if let Some((_, t)) = target {
            slots.push(("target".to_owned(), image(t)?));
            order.push("target".to_owned());
            stamp(&mut slots, &mut order, meta.by_ref().take(2));
        }
        stamp(&mut slots, &mut order, meta);
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain: Vec::new(),
            notes,
        })
    }
}

impl Family for NiftiImages {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let layout = o.text("layout")?;
        let contrast = (layout == "contrast")
            .then(|| o.flag("skip_nan_samples"))
            .transpose()?;
        Ok(NiftiImages {
            plan: o.precision()?,
            shape: Shape::of(layout),
            contrast,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let image = |x: Array<'static>| -> Result<Slot<'static>> {
            Image::new(x, None, Kind::Scalar, Domain::Image).map(Slot::Image)
        };
        if let Some(skip) = self.contrast {
            return self.contrast_item(e, skip);
        }
        let input = self.read(&e.path, "input")?;
        let frames = input.shape()[0];
        let mut slots = Vec::new();
        if !e.links.iter().any(|(r, _)| r == "target") {
            let mut copy = Array::zeros_of(input.dtype(), input.shape())?;
            copy.bytes_mut()?.copy_from_slice(input.bytes());
            slots.push(("target".to_owned(), image(copy)?));
        }
        slots.insert(0, ("input".to_owned(), image(input)?));
        for (role, path) in &e.links {
            slots.push((role.clone(), image(self.read(path, role)?)?));
        }
        let mut plain = Vec::new();
        if self.shape == Shape::Series {
            let order = (0..frames as i64).map(Meta::Int).collect();
            slots.push(("frame_order".to_owned(), Slot::Meta(Meta::List(order))));
            slots.push((
                "num_frames".to_owned(),
                Slot::Meta(Meta::Int(frames as i64)),
            ));
            plain = ["frame_order", "num_frames", "tr", "phase_encode_axis"]
                .map(String::from)
                .to_vec();
        }
        let mut order: Vec<String> = slots.iter().map(|(k, _)| k.clone()).collect();
        stamp(&mut slots, &mut order, &e.meta);
        Ok(Item {
            subject: Subject::new(slots)?,
            links: Vec::new(),
            order,
            plain,
            notes: Vec::new(),
        })
    }
}
