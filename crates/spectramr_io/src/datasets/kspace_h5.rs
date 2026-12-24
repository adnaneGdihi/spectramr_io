//! The item of `UniversalMRIDataset` on its `fastmri_h5` strategy (`FastMRIH5Strategy.load` then
//! `FastMRISubjectBuilder.build`): one entry is one file, or one leading-axis slice of it.
//!
//! - Read: `kspace` through `Hdf5Source` with the entry's slice as the selection, so a slice item
//!   decodes that slice only. A file without `kspace` serves `reconstruction_rss` (else `_esc`) as
//!   an image; neither raises the owner's ValueError. A list mixing the two is refused at build
//!   unless `domain_mix` is `per_file` (`domain_mix`). The owner's unconditional target read is
//!   skipped: no item it builds reads it.
//! - Held dtype (`data/precision.py`): complex as `target`, a trailing (re, im) axis as the
//!   complex of `as_float`, other floats as `target`, integers kept.
//! - Layout `_fastmri_to_torchio`: `(H, W)` -> `(1, H, W, 1)`; a slice `(C, H, W)` -> `(C, H, W,
//!   1)`; a volume `(S, H, W)` -> `(1, H, W, S)`; `(S, C, H, W)` -> `(C, H, W, S)`. Phase encode is
//!   the stored last axis, which is dim 2 of the item (dim -1 holds the slices).
//! - `image_domain_crop_or_pad`: the k-space is resized through its image (`fov_crop`) after the
//!   layout and before the coil head; the voxel spacing is read for the resized plane.
//! - Coils as stored: the coil processing is the chain's first stage (`CoilCombineTransform` at
//!   its head mount, `transforms/project/coil_head.rs`).
//!
//! Equivalence: bitwise (data, dtype, shape, order of keys). Peak memory: the read selection plus
//! one converted copy when a cast, a permute or a flatten applies.

use super::super::core::advise::advise_hdf5;
use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::hdf5;
use super::super::core::hdf5_source::Hdf5Source;
use super::super::core::reader::Reader;
use super::super::core::select::{out_shape, resolve};
use super::super::kernels::math::permute::permute_bytes;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta, Subject};
use super::domain_mix::{DomainMix, FileDomain, check, file_domain};
use super::family::{CoilHeadUse, Family, Key};
use super::fov_crop;
use super::held::{held, held_kspace};
use super::index::{Entry, map_distinct};
use super::item::{Item, Link};
use super::options::Options;
use super::spacing::inplane_spacing;
use super::steps::{read, selector, stamp};
use std::path::Path;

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
    let dt = a.dtype();
    if !matches!(
        dt,
        DType::C64
            | DType::C128
            | DType::F32
            | DType::F64
            | DType::F16
            | DType::I16
            | DType::U16
            | DType::I32
            | DType::U8
    ) {
        return Err(Error::Type(format!("cannot serve a {} array", dt.name())));
    }
    let mut out = Array::scratch(dt, &out_shape)?;
    permute_bytes(a.bytes(), dt.size(), &src_shape, &p, out.bytes_mut()?, 1)?;
    a.keep_spare();
    Ok(out)
}

fn header_text(open: &hdf5::Open) -> Result<Option<String>> {
    if let Some(s) = open.string_dataset("ismrmrd_header")? {
        return Ok(Some(s));
    }
    let attrs = open.file_attrs()?;
    Ok(attrs
        .iter()
        .find(|a| a.name == "ismrmrd_header")
        .and_then(|a| a.read_string().ok()))
}

/// `_read_kspace_shape`: the `kspace` shape with a trailing real/imaginary axis of 2 dropped,
/// `None` when the file, the dataset or a 2-D shape is missing (header only).
pub fn kspace_shape(path: &str) -> Option<Vec<usize>> {
    let lay = Hdf5Source::open(Path::new(path), &selector(None, "kspace"))
        .ok()?
        .layout();
    let mut shape = lay.shape;
    if !lay.dtype.is_complex() && shape.last() == Some(&2) {
        shape.pop();
    }
    (shape.len() >= 2).then_some(shape)
}

/// The shape the entry's selection of dataset `key` reads, or `None` when it cannot be read.
fn selected_shape(
    open: &hdf5::Open,
    path: &str,
    slice: Option<i64>,
    key: &str,
) -> Option<Vec<usize>> {
    let plan = open.plan(path, Some(key)).ok()?;
    let shape: Vec<usize> = plan.shape.iter().map(|&n| n as usize).collect();
    Some(out_shape(
        &resolve(&selector(slice, key).items, &shape).ok()?,
    ))
}

/// What an entry derives at build, with the file opened once and no samples read: the domain its
/// file serves (`domain_mix`) and its derived values. A file that cannot be opened derives
/// nothing: its item raises on read.
pub fn probe(
    path: &str,
    slice: Option<i64>,
    size: Option<[usize; 2]>,
) -> (Vec<(String, Meta)>, Option<FileDomain>) {
    let Ok(open) = hdf5::open(path) else {
        return (Vec::new(), None);
    };
    (derive(&open, path, slice, size), file_domain(&open))
}

/// The voxel spacing an entry's item is stamped with, from the file header and the array shape.
fn derive(
    open: &hdf5::Open,
    path: &str,
    slice: Option<i64>,
    size: Option<[usize; 2]>,
) -> Vec<(String, Meta)> {
    let shape = ["kspace", "reconstruction_rss", "reconstruction_esc"]
        .iter()
        .find_map(|k| selected_shape(open, path, slice, k));
    let (Some(mut shape), Ok(Some(xml))) = (shape, header_text(open)) else {
        return Vec::new();
    };
    if shape.len() > 2 && shape.last() == Some(&2) {
        shape.pop();
    }
    let Ok((t, _)) = tio_plan(&shape, slice.is_some()) else {
        return Vec::new();
    };
    let [rows, cols] = size.unwrap_or([t[1], t[2]]);
    inplane_spacing(&xml, t[3], rows, cols)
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
pub fn item(e: &Entry, plan: &PrecisionPlan, size: Option<[usize; 2]>) -> Result<Item> {
    let single = e.slice.is_some();
    let (primary, is_kspace) = match read(&e.path, e.slice, "kspace")? {
        Some(k) => (k, true),
        None => {
            let img = match read(&e.path, e.slice, "reconstruction_rss")? {
                Some(a) => Some(a),
                None => read(&e.path, e.slice, "reconstruction_esc")?,
            };
            let img = img.ok_or_else(|| {
                let header =
                    hdf5::open(&e.path).is_ok_and(|o| header_text(&o).ok().flatten().is_some());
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
    if let Some(size) = size {
        primary = fov_crop::crop_or_pad_item(primary, is_kspace, size)?;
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
    stamp(&mut slots, &mut order, e.derived.iter().chain(&e.meta));
    Ok(Item {
        subject: Subject::new(slots)?,
        links,
        order,
        plain: Vec::new(),
        notes: Vec::new(),
    })
}

/// `UniversalMRIDataset` on `fastmri_h5`: the precision plan every item is served with; the
/// build reads each distinct file's header once for its voxel spacing.
pub struct Universal {
    plan: PrecisionPlan,
    /// `kept_measurement`'s maps from the coil-map store (`coil_maps`, given only then).
    maps: bool,
    /// `domain_mix`, given only when it is `per_file`, so a refusing index keeps its bytes.
    mix: DomainMix,
    /// `image_domain_crop_or_pad`'s `[height, width]`, given only when declared.
    size: Option<[usize; 2]>,
}

impl Family for Universal {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let plan = o.precision()?;
        let mix = if o.given("domain_mix") {
            DomainMix::parse(o.text("domain_mix")?)?
        } else {
            DomainMix::Refuse
        };
        Ok(Universal {
            plan,
            maps: o.given("coil_maps") && o.flag("coil_maps")?,
            mix,
            size: fov_crop::option(o)?,
        })
    }

    fn derive(&self, entries: &mut [Entry]) -> Result<()> {
        let got = map_distinct(
            entries,
            |e| (e.path.clone(), e.slice.is_some()),
            |e| probe(&e.path, e.slice, self.size),
        )?;
        let mut domains = Vec::with_capacity(got.len());
        for (e, (derived, domain)) in entries.iter_mut().zip(got) {
            e.derived = derived;
            domains.push(domain);
        }
        let files: Vec<_> = entries
            .iter()
            .map(|e| e.path.as_str())
            .zip(domains)
            .collect();
        check(self.mix, &files)
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        item(e, &self.plan, self.size)
    }

    /// The chunks of the entry's slice of `kspace`, else of the reconstruction `item` falls back to.
    fn advise(&self, _i: usize, e: &Entry, _key: &Key) -> Result<u64> {
        for key in ["kspace", "reconstruction_rss", "reconstruction_esc"] {
            match advise_hdf5(Path::new(&e.path), &selector(e.slice, key)) {
                Err(Error::Key(_)) => continue,
                r => return r,
            }
        }
        Ok(0)
    }

    fn coil_head_use(&self) -> CoilHeadUse {
        if self.maps {
            CoilHeadUse::Read("the coil-map store is checked against the k-space it leaves")
        } else {
            CoilHeadUse::Last(&[])
        }
    }

    /// The store maps, checked against the k-space the coil head stage left (the owner attaches
    /// them after its coil processing, so a combined k-space raises the coil-count mismatch).
    fn after_heads(&self, e: &Entry, it: &mut Item) -> Result<()> {
        if !self.maps {
            return Ok(());
        }
        let name = if it.subject.contains("kspace") {
            "kspace"
        } else {
            "image"
        };
        let k = it
            .subject
            .image(name)
            .map_err(|_| Error::Value("the item has no k-space image".into()))?;
        let grid = (
            k.data().shape().to_vec(),
            k.data().dtype().is_complex(),
            *k.affine(),
        );
        let mut slots = Vec::new();
        super::coil_maps::fastmri(e, &grid, &mut slots, &mut it.order)?;
        for (n, v) in slots {
            it.subject.insert(n, v);
        }
        Ok(())
    }
}
