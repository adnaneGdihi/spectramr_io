//! The item of `UniversalMRIDataset` on its `nifti` strategy (`NiftiStrategy.load`, then
//! `FastMRISubjectBuilder.build` with coil mode `none`): the `nifti` and `nifti_paired` routes.
//!
//! - Read: the NIfTI reader (`core::nifti_source`) with the entry's slice as `(Ellipsis, k)` on
//!   the last on-disk axis, so a slice item decodes that run only; a paired entry reads its
//!   `target` link with the same selection.
//! - Held dtype: `.to(float_dtype(stored))`; a complex file keeps its real part, as torch's
//!   complex-to-real cast does (the owner's, reproduced).
//! - Layout, the owner's: `(X, Y)` -> `(1, X, Y, 1)`; `(X, Y, Z)` -> `(1, X, Y, Z)`, or after a
//!   slice `(X, Y, C)` -> `(C, X, Y, 1)`; `(X, Y, Z, C)` -> `(C, X, Y, Z)`. A slice of a 4-D file
//!   indexes its last axis `C`, not `Z` (the owner's). Rank 5 and above is refused by name.
//! - Affines: the primary's header affine; the target keeps its own when `np.allclose` to it,
//!   else takes the primary's (`_enforce_consistent_affines`).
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
use super::super::core::select::{Ax, Form, Selector};
use super::super::sample::layout::permute_bytes;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::family::{Family, Key};
use super::held::held;
use super::index::Entry;
use super::item::{Item, Link};
use super::nifti_shapes::{Shape, bssfp_map, bssfp_stack, series};
use super::options::Options;
use super::steps::stamp;
use std::path::Path;

fn select(slice: Option<i64>) -> Selector {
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

/// The opened selection held as `to` (a complex file keeps its real part), its axes in the reverse
/// of the on-disk order (the reader's Fortran layout read as C order).
pub(super) fn read_reversed(src: Opened, to: DType) -> Result<Array<'static>> {
    let lay = src.layout();
    let rev: Vec<usize> = lay.shape.iter().rev().copied().collect();
    let mut raw = Array::zeros_of(lay.dtype, &rev)?;
    src.read_into(raw.bytes_mut()?)?;
    held(real_part(raw)?, to)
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
            return Err(Error::Unsupported(format!(
                "plane UniversalMRIDataset: a {}-D NIfTI read (shape {disk:?}) is not ported yet \
                 (data/datasets/universal_dataset.py serves its first row); see the port table \
                 in native/README.md.",
                disk.len()
            )));
        }
    })
}

/// One file's selection as the owner's held, laid-out tensor, with the header affine.
pub(super) fn volume(
    path: &str,
    slice: Option<i64>,
    plan: &PrecisionPlan,
) -> Result<(Array<'static>, Affine)> {
    let src = Opened::open(Path::new(path), &select(slice))?;
    let affine = src.header.affine()?;
    let lay = src.layout();
    let (shape, perm) = layout(&lay.shape, slice.is_some())?;
    let rev: Vec<usize> = lay.shape.iter().rev().copied().collect();
    let to = plan.float_dtype(lay.dtype);
    let x = read_reversed(src, to)?;
    let mut out = Array::zeros_of(to, &shape)?;
    permute_bytes(x.bytes(), to.size(), &rev, &perm, out.bytes_mut()?, 1)?;
    Ok((out, affine))
}

/// `np.allclose(a, b)`: `|a - b| <= 1e-8 + 1e-5 * |b|` everywhere.
fn allclose(a: &Affine, b: &Affine) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() <= 1e-8 + 1e-5 * y.abs())
}

/// `UniversalMRIDataset` on `nifti`: the precision plan.
pub struct UniversalNifti {
    plan: PrecisionPlan,
}

impl Family for UniversalNifti {
    fn parse(o: &Options<'_>) -> Result<Self> {
        Ok(UniversalNifti {
            plan: o.precision()?,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let (x, affine) = volume(&e.path, e.slice, &self.plan)?;
        let scale = Meta::Floats {
            shape: Vec::new(),
            values: vec![1.0],
            f32: true,
        };
        let image = Image::new(x, Some(affine), Kind::Scalar, Domain::Image)?;
        let mut slots = vec![
            ("kspace_scale".to_owned(), Slot::Meta(scale)),
            ("image".to_owned(), Slot::Image(image)),
        ];
        let mut links = vec![
            Link::shared("kspace", "image"),
            Link::same("input", "image"),
        ];
        match e.links.iter().find(|(r, _)| r == "target") {
            Some((_, path)) => {
                let (t, own) = volume(path, e.slice, &self.plan)?;
                let a = if allclose(&own, &affine) { own } else { affine };
                let target = Image::new(t, Some(a), Kind::Scalar, Domain::Image)?;
                slots.push(("target".to_owned(), Slot::Image(target)));
            }
            None => links.push(Link::shared("target", "image")),
        }
        let mut order: Vec<String> = ["kspace_scale", "image", "kspace", "input", "target"]
            .map(String::from)
            .to_vec();
        stamp(&mut slots, &mut order, &e.meta);
        Ok(Item {
            subject: Subject::new(slots)?,
            links,
            order,
            plain: Vec::new(),
            notes: Vec::new(),
        })
    }
}

/// `BidsPairedDataset`, `FieldRefDataset`, `OracleBssfpDataset`, `FMRIBoldSeriesDataset`: whole
/// NIfTI images with the identity affine, `input` the entry's file, then each link as the image of
/// its role in link order; without a `target` link the target is a copy of the input
/// (`anatomy.clone()`). The family name picks the owner's image shape (`nifti_shapes::Shape`).
///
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
        let contrast = match o.family() {
            "contrast_aware_paired" => Some(o.flag("skip_nan_samples")?),
            _ => None,
        };
        Ok(NiftiImages {
            plan: o.precision()?,
            shape: Shape::of(o.family()),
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
