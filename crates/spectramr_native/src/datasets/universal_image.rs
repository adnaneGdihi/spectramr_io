//! The item of `UniversalMRIDataset` on its `nifti` strategy (`NiftiStrategy.load`, then
//! `FastMRISubjectBuilder.build` with coil mode `none`), served by two kinds that differ only in
//! the reader: `universal_nifti` (`volume` member `universal`; the `nifti` and `nifti_paired`
//! routes) reads NIfTI through `nifti_volume::volume`, and `dicom_series` (the `dicom` route)
//! reads DICOM through `universal_dicom::volume`. Each refuses the other's files at build, so a
//! file has one reader.
//!
//! Affines: the primary's; the target keeps its own when `np.allclose` to it, else takes the
//! primary's (`_enforce_consistent_affines`). Equivalence: bitwise (a read, a cast and a
//! permutation). Peak memory: the read selection plus one converted copy per image.

use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::family::{Family, Key};
use super::index::Entry;
use super::item::{Item, Link};
use super::nifti_volume::volume as nifti;
use super::options::Options;
use super::steps::stamp;

/// One file's selection as the owner's held, laid-out tensor, with its affine.
pub(super) type Read = fn(&str, Option<i64>, &PrecisionPlan) -> Result<(Array<'static>, Affine)>;

/// Whether `path` is a NIfTI file by the suffixes the shell admits.
pub(super) fn is_nifti(path: &str) -> bool {
    let lower = path.to_lowercase();
    lower.ends_with(".nii") || lower.ends_with(".nii.gz")
}

/// Every path `entries` read: each primary, then its links.
pub(super) fn paths(entries: &[Entry]) -> impl Iterator<Item = &String> {
    entries
        .iter()
        .flat_map(|e| std::iter::once(&e.path).chain(e.links.iter().map(|(_, p)| p)))
}

/// `np.allclose(a, b)`: `|a - b| <= 1e-8 + 1e-5 * |b|` everywhere.
fn allclose(a: &Affine, b: &Affine) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() <= 1e-8 + 1e-5 * y.abs())
}

/// The universal item of entry `e`, every image read by `read`.
pub(super) fn item(e: &Entry, plan: &PrecisionPlan, read: Read) -> Result<Item> {
    let (x, affine) = read(&e.path, e.slice, plan)?;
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
            let (t, own) = read(path, e.slice, plan)?;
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

/// `UniversalMRIDataset` on `nifti` over NIfTI files: the precision plan.
pub struct UniversalNifti {
    plan: PrecisionPlan,
}

impl Family for UniversalNifti {
    fn parse(o: &Options<'_>) -> Result<Self> {
        Ok(UniversalNifti {
            plan: o.precision()?,
        })
    }

    fn derive(&self, entries: &mut [Entry]) -> Result<()> {
        match paths(entries).find(|p| !is_nifti(p)) {
            Some(p) => Err(Error::Value(format!(
                "universal_nifti reads .nii and .nii.gz files; {p:?} is neither (planned \
                 refusal dicom_files: a DICOM file or series is dicom_series)"
            ))),
            None => Ok(()),
        }
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        item(e, &self.plan, nifti)
    }
}
