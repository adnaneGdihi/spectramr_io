//! The checks `hdf5_writer::write_plan` relies on, made once before its first byte: dataset and attribute names,
//! element types, ranks, chunk shapes, deflate levels and string lengths, as h5py and libhdf5
//! refuse them.

use super::error::{Error, Result};
use super::hdf5_ty::Slot;
use super::hdf5_types::type_message;
use super::hdf5_writer::{Attr, Contents, Dataset, Extra, Storage};
use super::hdf5_writer_chunks::guess_chunk;
use super::hdf5_writer_groups::{Tree, normal};
use super::hdf5_writer_meta::UNDEF;
use std::collections::{HashMap, HashSet};

/// The chunk shape h5py would use, checked as h5py and libhdf5 check it: no larger than the
/// dataset in any axis, or than its `max_shape` where it has one.
fn chunk_shape(d: &Dataset, given: &Option<Vec<usize>>, max: Option<&[u64]>) -> Result<Vec<u32>> {
    let current = d.view.shape();
    let bound: Vec<usize> = match max {
        Some(m) => m
            .iter()
            .map(|&x| if x == UNDEF { usize::MAX } else { x as usize })
            .collect(),
        None => current.to_vec(),
    };
    let shape = &bound[..];
    let chunks = match given {
        None => guess_chunk(current, d.view.item())?,
        Some(c) if c.len() != shape.len() => {
            return Err(Error::Value(format!(
                "{}: 'chunks' must have same rank as dataset shape",
                d.name
            )));
        }
        Some(c) if c.iter().zip(shape).any(|(c, n)| c > n) => {
            return Err(Error::Value(format!(
                "{}: Chunk shape must not be greater than data shape in any dimension. {c:?} is \
                 not compatible with {shape:?}",
                d.name
            )));
        }
        Some(c) => c.clone(),
    };
    let bytes = chunks.iter().product::<usize>() as u128 * d.view.item() as u128;
    if chunks.contains(&0) || bytes >= 1 << 32 {
        return Err(Error::Value(format!(
            "{}: chunk {chunks:?} must be positive and under 4 GiB",
            d.name
        )));
    }
    Ok(chunks.iter().map(|&c| c as u32).collect())
}

/// An attribute name is written NUL-terminated: empty or NUL-bearing names are refused (h5py
/// raises on an empty one and silently cuts at a NUL).
fn attr_name(name: &str) -> Result<()> {
    if name.is_empty() || name.contains('\0') {
        return Err(Error::Value(format!(
            "attribute name {name:?} is empty or contains a NUL"
        )));
    }
    Ok(())
}

/// A heap string's length is stored as a u32.
pub fn text_len(name: &str, n: usize) -> Result<()> {
    if u32::try_from(n).is_err() {
        return Err(Error::Value(format!(
            "{name:?}: a string of {n} bytes is past the 4 GiB a heap object holds"
        )));
    }
    Ok(())
}

/// libhdf5's `H5S_MAX_RANK`; the dataspace message stores the rank in one byte.
pub const MAX_RANK: usize = 32;

/// A [`Contents`] checked once: the link tree over every written name, and each dataset's type
/// message and chunk shape, which `write_plan` uses without deciding them again.
pub struct Plan<'a> {
    pub(super) contents: &'a Contents<'a>,
    pub(super) names: Vec<&'a str>,
    pub(super) tree: Tree<'a>,
    pub(super) types: Vec<Vec<u8>>,
    pub(super) chunks: Vec<Option<Vec<u32>>>,
    /// Per dataset: its [`Extra`], the maximum extent of each axis (`UNDEF` unlimited) and the
    /// variable-length slots of one element.
    pub(super) extras: Vec<Option<&'a Extra<'a>>>,
    pub(super) max: Vec<Option<Vec<u64>>>,
    pub(super) slots: Vec<Vec<Slot>>,
}

fn attrs_ok(attrs: &[(&str, Attr)]) -> Result<()> {
    for (name, a) in attrs {
        attr_name(name)?;
        match a {
            Attr::Data {
                dtype, big, shape, ..
            } => {
                type_message(*dtype, *big)?;
                if shape.len() > MAX_RANK {
                    return Err(Error::Value(format!(
                        "attribute {name:?} has rank {}; HDF5 holds at most {MAX_RANK} dimensions",
                        shape.len()
                    )));
                }
            }
            Attr::Raw { ty, shape, bytes } => {
                ty.check(name)?;
                let n: usize = shape.iter().product();
                if ty.has_vlen() || bytes.len() != n * ty.size() || shape.len() > MAX_RANK {
                    return Err(Error::Value(format!(
                        "attribute {name:?}: {} bytes do not hold shape {shape:?} of a fixed-size type",
                        bytes.len()
                    )));
                }
            }
            Attr::Text { value, .. } => text_len(name, value.len())?,
            Attr::Texts { values, .. } => {
                for v in values.iter() {
                    text_len(name, v.len())?;
                }
            }
        }
    }
    if attrs.len() > u16::MAX as usize {
        return Err(Error::Value(format!(
            "{} attributes exceed 65535",
            attrs.len()
        )));
    }
    Ok(())
}

/// A userblock is a power of two of at least 512 bytes, as libhdf5 requires.
fn options_ok(o: &super::hdf5_writer::FileOptions) -> Result<()> {
    let u = o.userblock;
    if u != 0 && (u < 512 || !u.is_power_of_two() || u > 1 << 30) {
        return Err(Error::Value(format!(
            "User block size must be a power of 2, at least 512 and at most 1 GiB, not {u}"
        )));
    }
    Ok(())
}

/// The [`Extra`] of dataset `d`: type, slots, maximum extent; `(type message, max, slots)`.
type Typed = (Vec<u8>, Option<Vec<u64>>, Vec<Slot>);

fn extra_of(d: &Dataset, e: Option<&Extra>) -> Result<Typed> {
    let Some(e) = e else {
        return Ok((type_message(d.dtype, d.big)?, None, Vec::new()));
    };
    let name = d.name;
    let (msg, slots) = match &e.ty {
        None => (type_message(d.dtype, d.big)?, Vec::new()),
        Some(t) => {
            t.check(name)?;
            if t.size() != d.view.item() {
                return Err(Error::Value(format!(
                    "dataset {name:?}: its type is {} bytes, its elements {}",
                    t.size(),
                    d.view.item()
                )));
            }
            let mut slots = Vec::new();
            t.slots(0, &mut slots)?;
            (t.message()?, slots)
        }
    };
    let want = d.view.len() * slots.len();
    if e.vlen.len() != want || (slots.is_empty() && !e.vlen.is_empty()) {
        return Err(Error::Value(format!(
            "dataset {name:?} has {want} variable-length values, {} given",
            e.vlen.len()
        )));
    }
    if !slots.is_empty() && !matches!(d.storage, Storage::Contiguous) {
        return Err(Error::Unsupported(format!(
            "dataset {name:?}: variable-length values are written contiguous, not chunked or filtered"
        )));
    }
    for (i, v) in e.vlen.iter().enumerate() {
        text_len(name, v.len())?;
        let item = slots[i % slots.len()].item;
        if v.len() % item != 0 {
            return Err(Error::Value(format!(
                "dataset {name:?}: a variable-length value of {} bytes is not whole {item}-byte items",
                v.len()
            )));
        }
    }
    let max = match e.max_shape {
        None => None,
        Some(m) => {
            let shape = d.view.shape();
            if m.len() != shape.len() || shape.is_empty() {
                return Err(Error::Value(format!(
                    "dataset {name:?}: maxshape {m:?} must have the rank of shape {shape:?}"
                )));
            }
            if m.iter().zip(shape).any(|(m, n)| m.is_some_and(|m| m < *n)) {
                return Err(Error::Value(format!(
                    "dataset {name:?}: maxshape {m:?} is smaller than shape {shape:?}"
                )));
            }
            if !matches!(d.storage, Storage::Chunked { .. }) {
                return Err(Error::Value(format!(
                    "dataset {name:?}: a resizable dataset is chunked"
                )));
            }
            Some(m.iter().map(|m| m.map_or(UNDEF, |m| m as u64)).collect())
        }
    };
    Ok((msg, max, slots))
}

/// Every check the write makes before its first byte: names, element types, ranks, chunk shapes,
/// levels, attributes and string lengths.
pub fn plan<'a>(f: &'a Contents<'a>) -> Result<Plan<'a>> {
    options_ok(&f.options)?;
    let mut names: Vec<&str> = f.datasets.iter().map(|d| d.name).collect();
    names.extend(f.strings.iter().map(|t| t.name));
    let tree = Tree::new(&names, f.groups)?;
    attrs_ok(f.attrs)?;
    let written: HashSet<&str> = f.datasets.iter().map(|d| d.name).collect();
    let extra_of_name: HashMap<&str, &Extra> = f.extras.iter().map(|e| (e.name, e)).collect();
    for e in f.extras {
        if !written.contains(e.name) {
            return Err(Error::Key(format!(
                "extras for {:?}, which is not an array written",
                e.name
            )));
        }
    }
    let (mut types, mut chunks) = (Vec::new(), Vec::new());
    let (mut extras, mut maxes, mut slots) = (Vec::new(), Vec::new(), Vec::new());
    for d in f.datasets {
        let extra = extra_of_name.get(d.name).copied();
        let (msg, max, s) = extra_of(d, extra)?;
        types.push(msg);
        extras.push(extra);
        slots.push(s);
        if d.view.shape().len() > MAX_RANK {
            return Err(Error::Value(format!(
                "dataset {:?} has rank {}; HDF5 holds at most {MAX_RANK} dimensions",
                d.name,
                d.view.shape().len()
            )));
        }
        chunks.push(match &d.storage {
            Storage::Contiguous => None,
            Storage::Chunked { chunks, filters } => {
                let dims = chunk_shape(d, chunks, max.as_deref())?;
                if filters.deflate.is_some_and(|l| l > 9) {
                    return Err(Error::Value(format!(
                        "GZIP setting must be an integer from 0-9, not {:?}",
                        filters.deflate
                    )));
                }
                Some(dims)
            }
        });
        maxes.push(max);
    }
    let groups: HashSet<String> = tree.group_paths().into_iter().collect();
    let named: HashSet<&str> = names.iter().copied().collect();
    for (owner, list) in f.object_attrs {
        if !named.contains(owner) && !groups.contains(&normal(owner)) {
            return Err(Error::Key(format!(
                "attributes for {owner:?}, which is not written"
            )));
        }
        attrs_ok(list)?;
    }
    for t in f.strings {
        text_len(t.name, t.value.len())?;
    }
    Ok(Plan {
        contents: f,
        names,
        tree,
        types,
        chunks,
        extras,
        max: maxes,
        slots,
    })
}
