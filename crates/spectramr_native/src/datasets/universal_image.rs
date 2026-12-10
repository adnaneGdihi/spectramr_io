//! The item of `UniversalMRIDataset` on its `nifti` strategy (`NiftiStrategy.load`, then
//! `FastMRISubjectBuilder.build` with coil mode `none`), served by one family over two readers:
//! `universal_nifti` (`volume` member `universal`; the `nifti` and `nifti_paired` routes) reads
//! NIfTI through `nifti_volume::volume`, and `dicom_series` (the `dicom` route) reads DICOM through
//! `universal_dicom::volume`. Each refuses the other's files at build, with the planned refusal of
//! `UniversalMRIDataset` (this check is the one owner; the Python shell does not repeat it), so a
//! file has one reader.
//!
//! Affines: the primary's; the target keeps its own when `np.allclose` to it, else takes the
//! primary's (`_enforce_consistent_affines`). Equivalence: bitwise (a read, a cast and a
//! permutation). Peak memory: the read selection plus one converted copy per image.

use super::super::core::error::Result;
use super::super::core::geometry::Affine;
use super::super::core::nifti_writer::allclose;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::family::{Family, Key};
use super::index::Entry;
use super::item::{Item, Link};
use super::nifti_shapes::is_nifti;
use super::options::Options;
use super::planned::UNIVERSAL_NIFTI;
use super::steps::stamp;
use super::{nifti_volume, universal_dicom};
use std::marker::PhantomData;

/// One file's selection as the owner's held, laid-out tensor, with its affine.
pub(super) type Read = fn(&str, Option<i64>, &PrecisionPlan) -> Result<(Array<'static>, Affine)>;

/// The reader of a universal family, the files it refuses and the planned option naming them.
pub trait Format: Send + Sync + 'static {
    const READ: Read;
    const PLANNED: &'static str;
    fn refuses(path: &str) -> bool;
}

pub struct Nifti;
pub struct Dicom;

impl Format for Nifti {
    const READ: Read = nifti_volume::volume;
    const PLANNED: &'static str = "dicom_files";
    fn refuses(path: &str) -> bool {
        !is_nifti(path)
    }
}

impl Format for Dicom {
    const READ: Read = universal_dicom::volume;
    const PLANNED: &'static str = "nifti_files";
    /// A NIfTI file, or the `.hdr` of a NIfTI/Analyze pair, which the facade also reads as NIfTI.
    fn refuses(path: &str) -> bool {
        is_nifti(path) || path.to_lowercase().ends_with(".hdr")
    }
}

/// Every path `entries` read: each primary, then its links.
fn paths(entries: &[Entry]) -> impl Iterator<Item = &String> {
    entries
        .iter()
        .flat_map(|e| std::iter::once(&e.path).chain(e.links.iter().map(|(_, p)| p)))
}

/// The universal item of entry `e`, every image read by `read`.
fn item(e: &Entry, plan: &PrecisionPlan, read: Read) -> Result<Item> {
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

/// `UniversalMRIDataset` on `nifti` over the files of format `F`: the precision plan.
pub struct Universal<F> {
    plan: PrecisionPlan,
    format: PhantomData<F>,
}

pub type UniversalNifti = Universal<Nifti>;
pub type DicomSeries = Universal<Dicom>;

impl<F: Format> Family for Universal<F> {
    fn parse(o: &Options<'_>) -> Result<Self> {
        Ok(Universal {
            plan: o.precision()?,
            format: PhantomData,
        })
    }

    fn derive(&self, entries: &mut [Entry]) -> Result<()> {
        match paths(entries).find(|p| F::refuses(p)) {
            Some(p) => UNIVERSAL_NIFTI.refuse(&[(F::PLANNED.into(), Meta::Str(p.clone()))]),
            None => Ok(()),
        }
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        item(e, &self.plan, F::READ)
    }
}
