//! `IsmrmrdKspaceDataset` (`data/datasets/ismrmrd_dataset.py`) as the source `ismrmrd`: it reads
//! and serves, and reconstructs nothing (data-layer ruling, section 8.2). The recon is the row's
//! head: `NufftAdjointRecon` (density compensation and the adjoint NUFFT, per coil) then
//! `CoilCombineTransform` at its head mount (`rss_image`), which write `input` and `target`.
//!
//! Per entry, through `core::ismrmrd` with the owner's `include` (the native reader path of
//! `IsmrmrdStrategy.load`): `kspace` = the acquisitions `(A, C, S)` as `(2C, A, S, 1)` re/im
//! channels (`complex_to_channel_stacked` of `permute(1, 0, 2)`, `as_float`); `trajectory` = the
//! stored `(A, S, td)` float32 in `coordinate_dtype`; under `paired_trajectory`,
//! `trajectory_measured` (the same tensor object, as the owner's no-op `.to`) and
//! `trajectory_nominal` (the trajectory of the entry's `trajectory_nominal` link, resolved by the
//! shell with the owner's `resolve_nominal_file`). The image size for the head, `im_size` or the
//! first encoding's `encodedSpace/matrixSize` `[x, y]`, is handed over as metadata
//! [`SIZE_KEY`], which the head removes. Key order is the owner's.
//!
//! Differences from the owner, each pinned in `tests/unit/data/plane/datasets/test_ismrmrd.py`:
//! the nominal file's k-space is not read (the owner reads and drops it), so only its trajectory's
//! faults raise; the nominal link is resolved at construction (the owner globs per item), and a
//! fault in it raises before one in the recon. Equivalence: `kspace` and the trajectories bitwise.
//! No threads (one permute on the calling thread). Peak memory: the read `8 A C S` bytes, its
//! permuted copy and the channel stack `8 A C S`, and the trajectories `4 A S td` each.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::ismrmrd::Ismrmrd;
use super::super::core::ismrmrd_matrix::first_encoded_matrix;
use super::super::core::reader::{Attr, Attrs, Reader};
use super::super::core::select::Selector;
use super::super::kernels::math::permute::permute_threads;
use super::super::sample::layout::complex_to_channel_stacked;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Entry as Slot, Meta, Subject};
use super::family::{Family, Key};
use super::index::Entry;
use super::item::{Item, Link};
use super::options::Options;
use super::steps::float_image;
use num_complex::Complex;
use std::path::Path;

/// The metadata key the source hands the head its image size under.
pub const SIZE_KEY: &str = "ismrmrd_im_size";
/// The link role of an entry's nominal-trajectory file.
pub const NOMINAL: &str = "trajectory_nominal";

pub struct IsmrmrdSource {
    include: Vec<String>,
    im_size: Option<(i64, i64)>,
    paired: bool,
    plan: PrecisionPlan,
}

impl Family for IsmrmrdSource {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let im_size = if o.given("im_size") {
            match o.ints("im_size")?.as_slice() {
                &[h, w] => Some((h, w)),
                _ => {
                    return Err(Error::Value(
                        "ismrmrd.im_size must be [H, W] (two ints) or null.".into(),
                    ));
                }
            }
        } else {
            None
        };
        Ok(IsmrmrdSource {
            include: o.texts("include")?,
            im_size,
            paired: o.flag("paired_trajectory")?,
            plan: o.precision()?,
        })
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        self.read(e)
    }
}

fn attr<'a>(attrs: &'a Attrs, k: &str) -> Option<&'a Attr> {
    attrs.iter().find(|(n, _)| n == k).map(|(_, v)| v)
}

/// The reader's trajectory attr `(A, S, td)` float32 as an array, or `None` (`td = 0`).
fn trajectory(attrs: &Attrs, plan: &PrecisionPlan) -> Result<Option<Array<'static>>> {
    let Some(Attr::Array(DType::F32, shape, bytes)) = attr(attrs, "trajectory") else {
        return Ok(None);
    };
    let v: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect();
    let a = Array::owned(shape, v)?;
    if plan.coordinate_dtype(DType::F32) == DType::F64 {
        return Ok(Some(super::held::held(a, DType::F64)?));
    }
    Ok(Some(a))
}

fn open(path: &str, include: &[String]) -> Result<(Ismrmrd, Attrs)> {
    let src = Ismrmrd::open_with(Path::new(path), &Selector::all(), include)?;
    let attrs = src.attrs()?;
    Ok((src, attrs))
}

/// `(C, A, S)` re/im channels of the `(A, C, S)` acquisitions, in the plan's float dtype.
fn channels<T>(k: &[Complex<f32>], s: [usize; 3], wide: impl Fn(f32) -> T) -> Result<Vec<T>>
where
    T: super::super::kernels::math::Real,
{
    let z: Vec<Complex<T>> = k
        .iter()
        .map(|v| Complex::new(wide(v.re), wide(v.im)))
        .collect();
    let mut p = vec![Complex::new(T::ZERO, T::ZERO); z.len()];
    permute_threads(&z, &s, &[1, 0, 2], &mut p, 1)?;
    drop(z);
    let mut out = vec![T::ZERO; 2 * p.len()];
    complex_to_channel_stacked(&p, &[s[1], s[0], s[2]], 0, &mut out)?;
    Ok(out)
}

impl IsmrmrdSource {
    fn size(&self, attrs: &Attrs) -> Result<(i64, i64)> {
        if let Some(s) = self.im_size {
            return Ok(s);
        }
        let xml = match attr(attrs, "xml") {
            Some(Attr::Str(x)) => x.as_str(),
            _ => "",
        };
        match first_encoded_matrix(xml)? {
            Some([x, y, _]) if x > 0 && y > 0 => Ok((x, y)),
            _ => Err(Error::Value(
                "ismrmrd_kspace: no im_size set and the XML header carries no encodedSpace \
                 matrixSize — declare data.ismrmrd.im_size=[H, W]."
                    .into(),
            )),
        }
    }

    pub fn read(&self, e: &Entry) -> Result<Item> {
        let (src, attrs) = open(&e.path, &self.include)?;
        let lay = src.layout();
        let mut raw = Array::zeros_of(DType::C64, &lay.shape)?;
        src.read_into(raw.bytes_mut()?)?;
        let traj = trajectory(&attrs, &self.plan)?.ok_or_else(|| {
            Error::Value(format!(
                "ismrmrd_kspace requires a measured trajectory but {} has \
                 trajectory_dimensions=0 (Cartesian?).",
                e.path
            ))
        })?;
        let (h, w) = self.size(&attrs)?;
        let &[a, c, s] = lay.shape.as_slice() else {
            return Err(Error::Value(format!(
                "ismrmrd read of shape {:?}",
                lay.shape
            )));
        };
        let k = raw.view::<Complex<f32>>()?;
        let shape = [2 * c, a, s, 1];
        let ks = if self.plan.target(DType::C64) == DType::C128 {
            Array::owned(&shape, channels(k, [a, c, s], f64::from)?)?
        } else {
            Array::owned(&shape, channels(k, [a, c, s], |v| v)?)?
        };
        drop(raw);
        let mut slots = vec![
            ("kspace".to_owned(), float_image(ks, &self.plan)?),
            (
                "trajectory".to_owned(),
                Slot::Array {
                    data: traj,
                    bool: false,
                },
            ),
            (
                SIZE_KEY.to_owned(),
                Slot::Meta(Meta::List(vec![Meta::Int(h), Meta::Int(w)])),
            ),
        ];
        let mut order: Vec<String> = ["input", "target", "kspace", "trajectory"]
            .map(str::to_owned)
            .to_vec();
        let mut links = Vec::new();
        if self.paired {
            slots.push((
                NOMINAL.to_owned(),
                Slot::Array {
                    data: self.nominal(e)?,
                    bool: false,
                },
            ));
            order.extend(["trajectory_measured".to_owned(), NOMINAL.to_owned()]);
            links.push(Link::same("trajectory_measured", "trajectory"));
        }
        Ok(Item {
            subject: Subject::new(slots)?,
            links,
            order,
            plain: Vec::new(),
            notes: Vec::new(),
        })
    }

    fn nominal(&self, e: &Entry) -> Result<Array<'static>> {
        let path = e
            .links
            .iter()
            .find(|(role, _)| role == NOMINAL)
            .map(|(_, p)| p.as_str())
            .ok_or_else(|| {
                Error::Value(format!("ismrmrd entry {} has no {NOMINAL} link", e.path))
            })?;
        let (_, attrs) = open(path, &self.include)?;
        trajectory(&attrs, &self.plan)?.ok_or_else(|| {
            Error::Value(format!(
                "paired nominal file {path} carries no measured trajectory \
                 (trajectory_dimensions=0) — cannot form Δk_true."
            ))
        })
    }
}
