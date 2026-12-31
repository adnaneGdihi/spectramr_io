//! What an HDF5 file holds, from its metadata: the members of a group in h5py's iteration order,
//! a key test, the attributes of any object, and a string dataset's bytes. No numeric
//! dataset byte is read. Callers open with `hdf5::open_probe`, so a probe holds no handle after it.
//!
//! Peak memory: the object headers and link tables of the group walked (and the one string read
//! for `string_bytes`); nothing grows with a dataset's size.
//!
//! Differences from h5py, each pinned in `native/tests/test_hdf5_probe.py`:
//! - members are groups and datasets; a dangling soft link, an external link and a committed
//!   datatype are not listed and test False (h5py lists them and tests True);
//! - a dtype outside `hdf5_types::numpy_spelling` is `None` (h5py gives a structured dtype);
//! - a creation-ordered group whose links are in dense storage is refused by name.

use super::hdf5::{Error, Open, Result, fmt_err, not_found};
use super::hdf5_attrs;
use super::hdf5_source::attr_dict;
use super::hdf5_types::numpy_spelling;
use super::reader::Attr;
use hdf5_reader::dataset::Dataset;
use hdf5_reader::group::Group;
use hdf5_reader::messages::HdfMessage;
use hdf5_reader::{Datatype, StringPadding, StringSize, VarLenKind};
use std::collections::HashMap;

pub struct Member {
    pub name: String,
    pub group: bool,
    pub shape: Vec<u64>,
    /// numpy's spelling of the element type; `None` for a group or a type without one.
    pub dtype: Option<String>,
}

pub(super) fn trimmed(path: &str) -> String {
    path.split('/')
        .filter(|c| !c.is_empty())
        .collect::<Vec<_>>()
        .join("/")
}

/// The group at `path` (`""` or `"/"` is the root); `Key` when it is absent or not a group.
pub(super) fn group_at(open: &Open, path: &str) -> Result<Group> {
    let p = trimmed(path);
    let got = if p.is_empty() {
        open.h5().root_group()
    } else {
        open.h5().group(&p)
    };
    got.map_err(|e| match not_found(&e) {
        true => Error::Key(format!("no group '{path}' ({e})")),
        false => fmt_err(e),
    })
}

/// Creation order of the links of `g` when it is indexed (h5py's `track_order=True`), else `None`.
fn creation_order(open: &Open, g: &Group) -> Result<Option<HashMap<String, u64>>> {
    let header = open
        .h5()
        .get_or_parse_header(g.address())
        .map_err(fmt_err)?;
    let indexed = header.messages.iter().any(|m| match m {
        HdfMessage::LinkInfo(li) => li.creation_order_indexed,
        _ => false,
    });
    if !indexed {
        return Ok(None);
    }
    let order = header.messages.iter().filter_map(|m| match m {
        HdfMessage::Link(l) => Some((l.name.clone(), l.creation_order?)),
        _ => None,
    });
    Ok(Some(order.collect()))
}

/// The groups and datasets directly under `path`, in h5py's iteration order: by name (bytes),
/// or by creation order in a group that indexes it.
pub fn members(open: &Open, path: &str) -> Result<Vec<Member>> {
    let g = group_at(open, path)?;
    let (groups, datasets) = g.member_names().map_err(fmt_err)?;
    let mut all: Vec<(String, bool)> = groups.into_iter().map(|n| (n, true)).collect();
    all.extend(datasets.into_iter().map(|n| (n, false)));
    match creation_order(open, &g)? {
        None => all.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes())),
        Some(order) => {
            if let Some((n, _)) = all.iter().find(|(n, _)| !order.contains_key(n)) {
                return Err(Error::Unsupported(format!(
                    "group '{path}' tracks creation order but link '{n}' is in dense storage"
                )));
            }
            all.sort_by_key(|(n, _)| order[n]);
        }
    }
    all.into_iter()
        .map(|(name, group)| {
            if group {
                return Ok(Member {
                    name,
                    group,
                    shape: Vec::new(),
                    dtype: None,
                });
            }
            let ds = g.dataset(&name).map_err(fmt_err)?;
            Ok(Member {
                shape: ds.shape().to_vec(),
                dtype: numpy_spelling(ds.dtype()),
                name,
                group,
            })
        })
        .collect()
}

/// h5py's `key in file` for a group or dataset: slashes walk groups, a leading or trailing `/`
/// is ignored, the root is always present.
pub fn contains(open: &Open, key: &str) -> Result<bool> {
    let p = trimmed(key);
    if p.is_empty() {
        // h5py: `"/" in f` is True, `"" in f` is False.
        return Ok(!key.is_empty());
    }
    let (parent, last) = p.rsplit_once('/').unwrap_or(("", &p));
    let g = match group_at(open, parent) {
        Ok(g) => g,
        Err(Error::Key(_)) => return Ok(false),
        Err(e) => return Err(e),
    };
    let (groups, datasets) = g.member_names().map_err(fmt_err)?;
    Ok(groups.iter().chain(&datasets).any(|n| n == last))
}

/// The attributes of the object at `path` (the root's for `""` or `"/"`), as h5py hands them back.
pub fn attrs(open: &Open, path: &str) -> Result<Attr> {
    let p = trimmed(path);
    if p.is_empty() {
        return attr_dict(&open.file_attrs()?);
    }
    match group_at(open, &p) {
        Ok(g) => return attr_dict(&hdf5_attrs::of_group(open, &g)?),
        Err(Error::Key(_)) => {}
        Err(e) => return Err(e),
    }
    let ds = open.h5().dataset(&p).map_err(|e| match not_found(&e) {
        true => Error::Key(format!("no object '{path}'")),
        false => fmt_err(e),
    })?;
    attr_dict(&hdf5_attrs::of_dataset(open, &ds)?)
}

/// numpy's `bytes_` of one fixed-length string element as h5py converts it: cut at the first NUL
/// of a null-terminated type, then trailing NULs removed (a space-padded type keeps its spaces).
pub fn fixed_bytes(raw: &[u8], padding: &StringPadding) -> Vec<u8> {
    let mut b = raw.to_vec();
    if matches!(padding, StringPadding::NullTerminate)
        && let Some(i) = b.iter().position(|&c| c == 0)
    {
        b.truncate(i);
    }
    while b.last() == Some(&0) {
        b.pop();
    }
    b
}

/// The dataset at `key`; `Key` when it is absent.
pub(super) fn dataset_of(open: &Open, key: &str) -> Result<Dataset> {
    open.h5()
        .dataset(&trimmed(key))
        .map_err(|e| match not_found(&e) {
            true => Error::Key(format!("no dataset '{key}'")),
            false => fmt_err(e),
        })
}

/// One variable-length string of `ds` from its reference bytes, ended at its first NUL as
/// libhdf5's C string is.
pub(super) fn vlen_text(ds: &Dataset, reference: &[u8]) -> Result<Vec<u8>> {
    let mut b = ds
        .resolve_vlen_reference_bytes(reference, 1)
        .map_err(fmt_err)?;
    if let Some(i) = b.iter().position(|&c| c == 0) {
        b.truncate(i);
    }
    Ok(b)
}

/// h5py's `f[key][()]` of a scalar string dataset: `(bytes, fixed)`. A fixed-length value is
/// numpy's `bytes_` of the converted string (spaces of a space-padded type and trailing NULs
/// removed); a variable-length value ends at its first NUL, as libhdf5's C string does.
pub fn string_bytes(open: &Open, key: &str) -> Result<(Vec<u8>, bool)> {
    let ds = dataset_of(open, key)?;
    if !ds.shape().is_empty() {
        return Err(Error::Unsupported(format!(
            "'{key}' has shape {:?}; only a scalar string dataset is read as bytes",
            ds.shape()
        )));
    }
    match ds.dtype() {
        Datatype::String {
            size: StringSize::Fixed(n),
            padding,
            ..
        } => {
            let raw = ds.read_raw_bytes().map_err(fmt_err)?;
            Ok((
                fixed_bytes(raw.get(..*n as usize).unwrap_or(&raw), padding),
                true,
            ))
        }
        Datatype::String { .. }
        | Datatype::VarLen {
            kind: VarLenKind::String,
            ..
        } => {
            let reference = ds.read_raw_bytes().map_err(fmt_err)?;
            let b = vlen_text(&ds, &reference)?;
            Ok((b, false))
        }
        dt => Err(Error::Unsupported(format!(
            "'{key}' is not a string dataset ({dt:?})"
        ))),
    }
}
