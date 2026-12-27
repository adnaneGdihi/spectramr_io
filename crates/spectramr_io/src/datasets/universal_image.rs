//! The item of `UniversalMRIDataset` on its `nifti` strategy (`NiftiStrategy.load`, then
//! `FastMRISubjectBuilder.build` with coil mode `none`), served by one family over two readers:
//! `universal_nifti` (`volume` member `universal`; the `nifti` and `nifti_paired` routes) reads
//! NIfTI through `nifti_volume::volume`, and `dicom_series` (the `dicom` route) reads DICOM through
//! `universal_dicom::volume`; both serve `(C, X, Y, Z)` with a RAS affine. Each refuses the other's
//! files at build, with the planned refusal of `UniversalMRIDataset` (this check is the one owner;
//! the Python shell does not repeat it), so a file has one reader.
//!
//! Entry values (`derived`, not stamped): `volume` and `target_volume` name the image's volume in its
//! DICOM file or folder; any other name, a volume of a NIfTI file and a `target_volume` without a
//! target raise at build.
//!
//! Affines: the primary's; the target keeps its own when `np.allclose` to it, else takes the
//! primary's (`_enforce_consistent_affines`). Equivalence: bitwise (a read, a cast and a
//! permutation). Peak memory: the read selection plus one converted copy per image.

use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;
use super::super::core::nifti_writer::allclose;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::family::{Family, Key};
use super::index::Entry;
use super::item::{Item, Link};
use super::options::Options;
use super::planned::UNIVERSAL_NIFTI;
use super::steps::stamp;
use super::suffix::{is_nifti, suffix};
use super::{nifti_volume, universal_dicom};
use std::marker::PhantomData;

/// One image to read: its file or folder, its volume there when the entry names one, its slice.
pub struct Pick<'a> {
    pub path: &'a str,
    pub volume: Option<&'a str>,
    pub slice: Option<i64>,
}

/// One image's selection as the owner's held, laid-out tensor, with its affine.
pub type Read = fn(&Pick<'_>, &PrecisionPlan) -> Result<(Array<'static>, Affine)>;

const VOLUME: &str = "volume";
const TARGET_VOLUME: &str = "target_volume";

/// The reader of a universal family, the files it refuses and the planned option naming them.
pub trait Format: Send + Sync + 'static {
    const READ: Read;
    const PLANNED: &'static str;
    /// Whether one file or folder may hold several volumes, told apart by name.
    const VOLUMES: bool;
    fn refuses(path: &str) -> bool;
}

pub struct Nifti;
pub struct Dicom;

impl Format for Nifti {
    const READ: Read = |p, plan| nifti_volume::volume(p.path, p.slice, plan);
    const PLANNED: &'static str = "dicom_files";
    const VOLUMES: bool = false;
    fn refuses(path: &str) -> bool {
        !is_nifti(path)
    }
}

impl Format for Dicom {
    const READ: Read = universal_dicom::volume;
    const PLANNED: &'static str = "nifti_files";
    const VOLUMES: bool = true;
    /// A NIfTI file, or the `.hdr` of a NIfTI/Analyze pair, which the facade also reads as NIfTI.
    fn refuses(path: &str) -> bool {
        is_nifti(path) || suffix(path) == ".hdr"
    }
}

/// Every path `entries` read: each primary, then its links.
fn paths(entries: &[Entry]) -> impl Iterator<Item = &String> {
    entries
        .iter()
        .flat_map(|e| std::iter::once(&e.path).chain(e.links.iter().map(|(_, p)| p)))
}

/// The volume name entry `e` holds under `key`.
fn named<'a>(e: &'a Entry, key: &str) -> Result<Option<&'a str>> {
    match e.derived(key) {
        None | Some(Meta::None) => Ok(None),
        Some(Meta::Str(s)) => Ok(Some(s)),
        Some(v) => Err(Error::Type(format!(
            "{}: {key} is the name of a volume, not {v:?}",
            e.path
        ))),
    }
}

/// The entry values the family reads, checked at build; `several` is `Format::VOLUMES`.
fn check_names(e: &Entry, several: bool) -> Result<()> {
    let bad = |m: String| Err(Error::Value(format!("{}: {m}", e.path)));
    if let Some((k, _)) = e
        .derived
        .iter()
        .find(|(k, _)| ![VOLUME, TARGET_VOLUME].contains(&k.as_str()))
    {
        return bad(format!(
            "unknown entry value {k:?}; expected {VOLUME:?} or {TARGET_VOLUME:?}"
        ));
    }
    let (own, target) = (named(e, VOLUME)?, named(e, TARGET_VOLUME)?);
    if let (false, Some(n)) = (several, own.or(target)) {
        return bad(format!(
            "the entry names the volume {n:?}, but a NIfTI file is one volume"
        ));
    }
    if target.is_some() && e.link("target").is_none() {
        return bad("target_volume is given but the entry has no target".into());
    }
    Ok(())
}

/// The universal item of entry `e`, every image read by `read`.
fn item(e: &Entry, plan: &PrecisionPlan, read: Read) -> Result<Item> {
    let pick = |path, key| -> Result<Pick<'_>> {
        Ok(Pick {
            path,
            volume: named(e, key)?,
            slice: e.slice,
        })
    };
    let (x, affine) = read(&pick(&e.path, VOLUME)?, plan)?;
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
    match e.link("target") {
        Some(path) => {
            let (t, own) = read(&pick(path, TARGET_VOLUME)?, plan)?;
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
        if let Some(p) = paths(entries).find(|p| F::refuses(p)) {
            UNIVERSAL_NIFTI.refuse(&[(F::PLANNED.into(), Meta::Str(p.clone()))])?;
        }
        entries.iter().try_for_each(|e| check_names(e, F::VOLUMES))
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        item(e, &self.plan, F::READ)
    }
}
