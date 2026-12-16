//! Steps the dataset families share: the read of an entry's selection only, the linked files of a
//! role under a declared missing-file policy, and the stamps in the owner's order.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::hdf5_source::Hdf5Source;
use super::super::core::pt_read::PtTensor;
use super::super::core::reader::{Attr, Order, Reader};
use super::super::core::select::{Ax, Form, Selector};
use super::super::kernels::math::permute::permute_bytes;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Meta};
use super::held::as_float;
use super::index::Entry;
use std::path::Path;

/// `$body` with `$T` the real type of complex k-space `$d` (complex64: `f32`, complex128: `f64`).
macro_rules! by_complex {
    ($d:expr, $what:expr, |$T:ident| $body:expr) => {
        match $d {
            $crate::core::dtype::DType::C64 => {
                type $T = f32;
                $body
            }
            $crate::core::dtype::DType::C128 => {
                type $T = f64;
                $body
            }
            d => Err($crate::core::error::Error::Type(format!(
                "{} {}",
                $what,
                d.name()
            ))),
        }
    };
}
pub(super) use by_complex;

/// `a` as an image slot: scalar, image domain, no affine.
pub fn image_slot(a: Array<'static>) -> Result<Slot<'static>> {
    Ok(Slot::Image(Image::new(
        a,
        None,
        Kind::Scalar,
        Domain::Image,
    )?))
}

/// `a` held in the plan's float dtype, as an image slot.
pub fn float_image(a: Array<'static>, plan: &PrecisionPlan) -> Result<Slot<'static>> {
    image_slot(as_float(a, plan)?)
}

/// `added` placed in `order` just before `anchor` (at the end when absent) and pushed to `slots`.
pub fn insert_before(
    slots: &mut Vec<(String, Slot<'static>)>,
    order: &mut Vec<String>,
    anchor: &str,
    added: impl IntoIterator<Item = (String, Slot<'static>)>,
) {
    let at = order
        .iter()
        .position(|k| k == anchor)
        .unwrap_or(order.len());
    for (n, (k, v)) in added.into_iter().enumerate() {
        order.insert(at + n, k.clone());
        slots.push((k, v));
    }
}

/// Dataset `key` of a file, at leading-axis index `slice` or whole.
pub fn selector(slice: Option<i64>, key: &str) -> Selector {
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
pub fn read(path: &str, slice: Option<i64>, key: &str) -> Result<Option<Array<'static>>> {
    read_as::<Hdf5Source>(path, slice, key)
}

/// [`read`] through reader `R` (the entry `key` of an HDF5 file, a `.pt` archive, ...).
pub fn read_as<R: Reader>(
    path: &str,
    slice: Option<i64>,
    key: &str,
) -> Result<Option<Array<'static>>> {
    read_selected::<R>(path, &selector(slice, key))
}

/// A whole file through reader `R`, with no member key.
pub fn read_file<R: Reader>(path: &str) -> Result<Array<'static>> {
    let whole = Selector {
        items: Vec::new(),
        form: Form::None,
        repr: "None".into(),
        key: None,
    };
    read_selected::<R>(path, &whole)?.ok_or_else(|| Error::Key(format!("{path}: no array")))
}

pub(super) fn read_selected<R: Reader>(
    path: &str,
    sel: &Selector,
) -> Result<Option<Array<'static>>> {
    let src = match R::open(Path::new(path), sel) {
        Ok(s) => s,
        Err(Error::Key(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let lay = src.layout();
    if lay.order == Order::C {
        let mut a = Array::zeros_of(lay.dtype, &lay.shape)?;
        src.read_into(a.bytes_mut()?)?;
        return Ok(Some(a));
    }
    // Fortran bytes are the C array of the reversed shape; one permute gives `numpy.load`'s order.
    let rev: Vec<usize> = lay.shape.iter().rev().copied().collect();
    let mut raw = Array::zeros_of(lay.dtype, &rev)?;
    src.read_into(raw.bytes_mut()?)?;
    let perm: Vec<usize> = (0..rev.len()).rev().collect();
    let mut a = Array::zeros_of(lay.dtype, &lay.shape)?;
    permute_bytes(
        raw.bytes(),
        lay.dtype.size(),
        &rev,
        &perm,
        a.bytes_mut()?,
        1,
    )?;
    Ok(Some(a))
}

/// A `.pt` tensor (the root, or the entry at `key`) as torch loads it: the reader's raw float16
/// and bfloat16 words are held as those dtypes (the reader returns them as uint16).
pub fn read_pt(path: &str, key: Option<String>) -> Result<Array<'static>> {
    let sel = Selector {
        key,
        ..Selector::all()
    };
    let src = PtTensor::open(Path::new(path), &sel)?;
    let raw16 = src
        .attrs()?
        .into_iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("torch_dtype", Attr::Str(s)) if s == "float16" => Some(DType::F16),
            ("torch_dtype", Attr::Str(s)) if s == "bfloat16" => Some(DType::BF16),
            _ => None,
        });
    let lay = src.layout();
    let mut a = Array::zeros_of(raw16.unwrap_or(lay.dtype), &lay.shape)?;
    src.read_into(a.bytes_mut()?)?;
    Ok(a)
}

/// What a family does with a linked file that cannot be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    /// The item fails with the file's error.
    Raise,
    /// The file is dropped and its failure kept, in the owner's `name: ErrorType: message` form.
    Note,
}

/// The linked files of one role that were read (what `get` returned for each: its array, or what
/// a reader that places the values itself reports), their link positions, and the noted failures.
pub struct Linked<A = Array<'static>> {
    pub arrays: Vec<A>,
    pub positions: Vec<usize>,
    pub n_links: usize,
    pub failures: Vec<String>,
}

fn python_name(e: &Error) -> &'static str {
    match e {
        Error::Io(_) => "OSError",
        Error::Value(_) => "ValueError",
        Error::Key(_) => "KeyError",
        Error::Type(_) => "TypeError",
        Error::Unsupported(_) => "NotImplementedError",
        Error::Runtime(_) | Error::Index(_) | Error::Skip(_) => "RuntimeError",
        Error::Overflow(_) => "OverflowError",
        Error::MklUnavailable(_) => "NativeMklUnavailable",
        Error::Memory(_) => "MemoryError",
    }
}

/// Dataset `key` of every `role` link of `e` through `get` (the read and its held dtype), in
/// link order. An out-of-range slice always raises; other failures follow `missing`.
pub fn read_links<A>(
    e: &Entry,
    role: &str,
    key: &str,
    missing: Missing,
    mut get: impl FnMut(&str) -> Result<Option<A>>,
) -> Result<Linked<A>> {
    let mut out = Linked {
        arrays: Vec::new(),
        positions: Vec::new(),
        n_links: 0,
        failures: Vec::new(),
    };
    let paths = e.links.iter().filter(|(r, _)| r == role).map(|(_, p)| p);
    for (position, path) in paths.enumerate() {
        out.n_links += 1;
        let name = Path::new(path)
            .file_name()
            .map_or(path.clone(), |n| n.to_string_lossy().into());
        let exists = Path::new(path).exists();
        let got = if exists {
            get(path)
        } else {
            Err(Error::Io(format!("No such file or directory: '{path}'")))
        };
        let failure = match got {
            Ok(Some(a)) => {
                out.arrays.push(a);
                out.positions.push(position);
                continue;
            }
            Err(Error::Index(m)) => return Err(Error::Index(m)),
            _ if missing == Missing::Raise => {
                return Err(got
                    .err()
                    .unwrap_or_else(|| Error::Key(format!("{path}: '{key}'"))));
            }
            Ok(None) => format!("{name}: KeyError: '{key}'"),
            Err(Error::Io(m)) if !exists => format!("{name}: FileNotFoundError: {m}"),
            Err(err) => format!("{name}: {}: {err}", python_name(&err)),
        };
        out.failures.push(failure);
    }
    Ok(out)
}

/// `values` appended as stamps, in their order.
pub fn stamp<'a>(
    slots: &mut Vec<(String, Slot<'static>)>,
    order: &mut Vec<String>,
    values: impl IntoIterator<Item = &'a (String, Meta)>,
) {
    for (k, m) in values {
        order.push(k.clone());
        slots.push((k.clone(), Slot::Meta(m.clone())));
    }
}
