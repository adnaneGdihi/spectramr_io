//! A whole HDF5 file read into memory as the writer (`hdf5_writer`) takes it: datasets with
//! type, shape, storage and attributes, scalar string datasets and root attributes, in h5py's
//! iteration order. The read half of h5py's copy-through rewrite and of append mode.
//!
//! Peak memory: every carried dataset at once (a replaced dataset's data is never read).
//! Refused with `Unsupported`, naming the object: group attributes, empty groups, fixed-length
//! string attributes and datasets, and string datasets that are not scalar. Dropped top-level
//! names are never opened.

use super::dtype::DType;
use super::error::{Error, Result};
use super::hdf5::{self, Open};
use super::hdf5_data::{self, Dim};
use super::hdf5_list::{self, Member};
use super::hdf5_writer::{Filters, Storage};
use super::limits::try_zeroed;
use super::reader::Attr;
use hdf5_reader::{Attribute, Datatype, StringEncoding, StringSize, VarLenKind};
use std::path::Path;

/// An attribute as the writer takes it.
pub enum Owned {
    Text(String, Vec<u8>, bool),
    Texts(String, Vec<Vec<u8>>, bool),
    Data(String, DType, Vec<usize>, Vec<u8>),
}

impl Owned {
    pub fn name(&self) -> &str {
        match self {
            Owned::Text(n, ..) | Owned::Texts(n, ..) | Owned::Data(n, ..) => n,
        }
    }
}

pub enum Value {
    Array {
        dtype: DType,
        shape: Vec<usize>,
        bytes: Vec<u8>,
        storage: Storage,
    },
    /// A scalar string dataset: its bytes and whether UTF-8.
    Text(Vec<u8>, bool),
    /// A dataset the caller replaces: only its attributes are carried over.
    Replaced,
}

pub struct Node {
    pub name: String,
    pub value: Value,
    pub attrs: Vec<Owned>,
}

#[derive(Default)]
pub struct Tree {
    pub attrs: Vec<Owned>,
    pub nodes: Vec<Node>,
    /// The top-level names `drop_prefix` removed, in file order.
    pub dropped: Vec<String>,
}

pub struct Selection<'a> {
    pub drop_prefix: &'a [String],
    pub replace: &'a [&'a str],
}

fn unsupported(path: &str, what: &str) -> Error {
    Error::Unsupported(format!("HDF5 copy: {path}: {what}"))
}

fn owned(path: &str, a: &Attribute) -> Result<Owned> {
    let name = a.name.clone();
    let encoding = match &a.datatype {
        Datatype::String {
            size: StringSize::Fixed(_),
            ..
        } => {
            return Err(unsupported(
                path,
                &format!("attribute {name:?} is a fixed-length string"),
            ));
        }
        Datatype::String { encoding, .. }
        | Datatype::VarLen {
            kind: VarLenKind::String,
            encoding,
            ..
        } => Some(matches!(encoding, StringEncoding::Utf8)),
        _ => None,
    };
    let bad = |e: hdf5_reader::error::Error| unsupported(path, &format!("attribute {name:?}: {e}"));
    if let Some(utf8) = encoding {
        return match a.shape.len() {
            0 => Ok(Owned::Text(
                name.clone(),
                a.read_string().map_err(bad)?.into_bytes(),
                utf8,
            )),
            1 => {
                let all = a.read_strings().map_err(bad)?;
                Ok(Owned::Texts(
                    name.clone(),
                    all.into_iter().map(String::into_bytes).collect(),
                    utf8,
                ))
            }
            _ => Err(unsupported(
                path,
                &format!("attribute {name:?} is a string array of rank > 1"),
            )),
        };
    }
    let dtype = hdf5::elem_of(&a.datatype)
        .map_err(|e| unsupported(path, &format!("attribute {name:?}: {e:?}")))?;
    let shape: Vec<usize> = a.shape.iter().map(|&n| n as usize).collect();
    let want = shape
        .iter()
        .try_fold(dtype.size(), |acc, &n| acc.checked_mul(n));
    let want = want.filter(|&w| w <= a.raw_data.len());
    let want =
        want.ok_or_else(|| unsupported(path, &format!("attribute {name:?} is truncated")))?;
    Ok(Owned::Data(
        name.clone(),
        dtype,
        shape,
        a.raw_data[..want].to_vec(),
    ))
}

/// In name order, as h5py iterates `attrs` (the file's creation order is not kept).
fn owned_all(path: &str, list: &[Attribute]) -> Result<Vec<Owned>> {
    let mut all = list
        .iter()
        .map(|a| owned(path, a))
        .collect::<Result<Vec<_>>>()?;
    all.sort_by(|a, b| a.name().as_bytes().cmp(b.name().as_bytes()));
    Ok(all)
}

/// The storage the file gave `plan`'s dataset, as the writer takes it.
fn storage_of(plan: &hdf5::Plan) -> Storage {
    let hdf5::Layout::Chunked { dims, .. } = &plan.layout else {
        return Storage::Contiguous;
    };
    let chunks: Vec<usize> = dims
        .iter()
        .zip(&plan.shape)
        .map(|(&c, &n)| c.min(n) as usize)
        .collect();
    if chunks.contains(&0) {
        return Storage::Contiguous;
    }
    let level = plan
        .filters
        .iter()
        .find(|f| f.0 == 1)
        .map(|f| f.1.first().copied().unwrap_or(4));
    let shuffle = plan.filters.iter().any(|f| f.0 == 2);
    Storage::Chunked {
        chunks: Some(chunks),
        filters: Filters {
            shuffle,
            deflate: level,
        },
    }
}

fn dataset(open: &Open, path: &str, full: &str, replaced: bool) -> Result<Node> {
    let ds = open.h5().dataset(full).map_err(hdf5::fmt_err)?;
    let attrs = owned_all(full, &ds.attributes())?;
    if replaced {
        return Ok(Node {
            name: full.into(),
            value: Value::Replaced,
            attrs,
        });
    }
    let is_text = matches!(
        ds.dtype(),
        Datatype::String { .. }
            | Datatype::VarLen {
                kind: VarLenKind::String,
                ..
            }
    );
    let value = match is_text {
        true => string_value(open, full, ds.dtype(), ds.shape())?,
        false => {
            let plan = open.plan(path, Some(full))?;
            hdf5_data::check_stored(&open.file, &plan)?;
            let shape: Vec<usize> = plan.shape.iter().map(|&n| n as usize).collect();
            let n = shape
                .iter()
                .try_fold(plan.elem.size(), |a, &d| a.checked_mul(d));
            let n = n.ok_or_else(|| unsupported(full, "shape overflows"))?;
            let mut bytes = try_zeroed::<u8>(n, full)?;
            let whole: Vec<Dim> = plan
                .shape
                .iter()
                .map(|&count| Dim { start: 0, count })
                .collect();
            hdf5_data::read(&open.file, open.id, &plan, &whole, &mut bytes)?;
            Value::Array {
                dtype: plan.elem,
                shape,
                bytes,
                storage: storage_of(&plan),
            }
        }
    };
    Ok(Node {
        name: full.into(),
        value,
        attrs,
    })
}

fn string_value(open: &Open, full: &str, dt: &Datatype, shape: &[u64]) -> Result<Value> {
    let utf8 = match dt {
        Datatype::String { encoding, .. }
        | Datatype::VarLen {
            kind: VarLenKind::String,
            encoding,
            ..
        } => {
            matches!(encoding, StringEncoding::Utf8)
        }
        _ => return Err(unsupported(full, &format!("element type {dt:?}"))),
    };
    if !shape.is_empty() {
        return Err(unsupported(
            full,
            &format!("string dataset of shape {shape:?}; only scalars are copied"),
        ));
    }
    let (bytes, fixed) = hdf5_list::string_bytes(open, full)?;
    match fixed {
        true => Err(unsupported(full, "fixed-length string dataset")),
        false => Ok(Value::Text(bytes, utf8)),
    }
}

fn walk(open: &Open, path: &str, group: &str, sel: &Selection, out: &mut Tree) -> Result<()> {
    let members: Vec<Member> = hdf5_list::members(open, group)?;
    if members.is_empty() && !group.is_empty() {
        return Err(unsupported(group, "empty group"));
    }
    for m in members {
        let full = if group.is_empty() {
            m.name.clone()
        } else {
            format!("{group}/{}", m.name)
        };
        if group.is_empty()
            && sel
                .drop_prefix
                .iter()
                .any(|p| m.name.starts_with(p.as_str()))
        {
            out.dropped.push(m.name);
            continue;
        }
        if !m.group {
            out.nodes.push(dataset(
                open,
                path,
                &full,
                sel.replace.contains(&full.as_str()),
            )?);
            continue;
        }
        if matches!(hdf5_list::attrs(open, &full)?, Attr::Dict(d) if !d.is_empty()) {
            return Err(unsupported(&full, "group attributes"));
        }
        walk(open, path, &full, sel, out)?;
    }
    Ok(())
}

/// The file at `path` without the dropped members; `replace` names datasets whose data is not read.
pub fn read_tree(path: &Path, sel: &Selection) -> Result<Tree> {
    let p = path
        .to_str()
        .ok_or_else(|| Error::Value("path is not valid UTF-8".into()))?;
    let open = hdf5::open_probe(p)?;
    let attrs = owned_all("/", &open.file_attrs()?)?;
    let mut tree = Tree {
        attrs,
        ..Tree::default()
    };
    walk(&open, p, "", sel, &mut tree)?;
    for name in sel.replace {
        if !tree
            .nodes
            .iter()
            .any(|n| n.name == *name && matches!(n.value, Value::Replaced))
        {
            return Err(Error::Value(format!(
                "replace names {name:?}, which is not a dataset of {p} outside drop_prefix"
            )));
        }
    }
    Ok(tree)
}

#[cfg(test)]
#[path = "hdf5_copy_tests.rs"]
mod tests;
