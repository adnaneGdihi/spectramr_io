//! A whole HDF5 file read into memory as the writer (`hdf5_writer`) takes it: datasets with
//! type, shape, storage and attributes, scalar string datasets and root attributes, in h5py's
//! iteration order. The read half of h5py's copy-through rewrite and of append mode.
//!
//! Peak memory: every carried dataset at once (a replaced dataset's data is never read).
//! Groups (empty ones, and those with attributes), fixed-length string attributes and datasets
//! and compound datasets are carried. Refused with `Unsupported`, naming the object: variable-length
//! sequence datasets, string datasets that are not scalar, fixed-length strings that are UTF-8 or
//! space-padded, and soft or external links. Dropped names are never opened.

use super::dtype::DType;
use super::error::{Error, Result};
use super::hdf5::{self, Open};
use super::hdf5_copy_raw::{max_of, raw_value, storage_from, string_value};
use super::hdf5_data::{self, Dim};
use super::hdf5_list;
use super::hdf5_ty::{Ty, from_lib};
use super::hdf5_writer::Storage;
use super::limits::try_zeroed;
use hdf5_reader::{Attribute, Datatype, StringEncoding, StringSize, VarLenKind};
use std::path::Path;

/// An attribute as the writer takes it.
pub enum Owned {
    Text(String, Vec<u8>, bool),
    Texts(String, Vec<Vec<u8>>, bool),
    Data(String, DType, Vec<usize>, Vec<u8>),
    /// A fixed-length string or compound value: its type, shape and C-order bytes.
    Raw(String, Ty, Vec<usize>, Vec<u8>),
}

impl Owned {
    pub fn name(&self) -> &str {
        match self {
            Owned::Text(n, ..) | Owned::Texts(n, ..) | Owned::Data(n, ..) | Owned::Raw(n, ..) => n,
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
    /// A dataset of a fixed-size type beyond the numeric ones (compound, fixed-length string).
    Raw {
        ty: Ty,
        shape: Vec<usize>,
        bytes: Vec<u8>,
        storage: Storage,
    },
    /// A group the file holds empty or with attributes (its members are their own nodes).
    Group,
    /// A dataset the caller replaces: only its attributes are carried over.
    Replaced,
}

pub struct Node {
    pub name: String,
    pub value: Value,
    pub attrs: Vec<Owned>,
    /// The largest extent of each axis (`None` unlimited) of a dataset that can grow.
    pub max: Option<Vec<Option<usize>>>,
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
    /// Exact paths (a dataset, or a group with everything below it) to leave out, as `del f[p]`.
    pub drop: &'a [String],
    pub replace: &'a [&'a str],
}

pub(super) fn unsupported(path: &str, what: &str) -> Error {
    Error::Unsupported(format!("HDF5 copy: {path}: {what}"))
}

fn owned(path: &str, a: &Attribute) -> Result<Owned> {
    let name = a.name.clone();
    let encoding = match &a.datatype {
        Datatype::String {
            size: StringSize::Fixed(_),
            ..
        } => {
            let Some(Ty::Fixed(n)) = from_lib(&a.datatype) else {
                return Err(unsupported(
                    path,
                    &format!("attribute {name:?} is a UTF-8 or space-padded fixed-length string"),
                ));
            };
            let shape: Vec<usize> = a.shape.iter().map(|&n| n as usize).collect();
            let want = shape.iter().product::<usize>() * n;
            let bytes = a
                .raw_data
                .get(..want)
                .ok_or_else(|| unsupported(path, &format!("attribute {name:?} is truncated")))?;
            return Ok(Owned::Raw(
                name.clone(),
                Ty::Fixed(n),
                shape,
                bytes.to_vec(),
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
    match &plan.layout {
        hdf5::Layout::Chunked { dims, .. } => storage_from(
            dims.iter().map(|&c| u64::from(c)),
            &plan.shape,
            &plan.filters,
        ),
        _ => Storage::Contiguous,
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
            max: None,
        });
    }
    let is_text = matches!(
        ds.dtype(),
        Datatype::String {
            size: StringSize::Variable,
            ..
        } | Datatype::VarLen {
            kind: VarLenKind::String,
            ..
        }
    ) || (matches!(ds.dtype(), Datatype::String { .. }) && ds.shape().is_empty());
    let raw = !is_text && hdf5::elem_of(ds.dtype()).is_err();
    let value = match (is_text, raw) {
        (true, _) => string_value(open, full, &ds)?,
        (false, true) => raw_value(open, full, &ds)?,
        (false, false) => {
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
        max: max_of(&ds),
    })
}

fn walk(open: &Open, path: &str, group: &str, sel: &Selection, out: &mut Tree) -> Result<()> {
    super::hdf5_links::require_hard(open, group)?;
    for m in hdf5_list::members(open, group)? {
        let full = if group.is_empty() {
            m.name.clone()
        } else {
            format!("{group}/{}", m.name)
        };
        let prefixed = group.is_empty()
            && sel
                .drop_prefix
                .iter()
                .any(|p| m.name.starts_with(p.as_str()));
        if prefixed || sel.drop.contains(&full) {
            out.dropped.push(full);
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
        let attrs = open
            .h5()
            .group(&full)
            .and_then(|g| g.attributes())
            .map_err(hdf5::fmt_err)?;
        let attrs = owned_all(&full, &attrs)?;
        let before = out.nodes.len();
        walk(open, path, &full, sel, out)?;
        // A group is its own node only when its members do not make it exist.
        if !attrs.is_empty() || out.nodes.len() == before {
            out.nodes.push(Node {
                name: full,
                value: Value::Group,
                attrs,
                max: None,
            });
        }
    }
    Ok(())
}

/// The file at `path` without the dropped members; `replace` names datasets whose data is not read.
pub fn read_tree(path: &Path, sel: &Selection) -> Result<Tree> {
    let p = path
        .to_str()
        .ok_or_else(|| Error::Value("path is not valid UTF-8".into()))?;
    let open = hdf5::open_probe(p)?;
    if open.h5().superblock().base_address > 0 {
        return Err(unsupported("/", "a user block, which a rewrite would drop"));
    }
    let attrs = owned_all("/", &open.file_attrs()?)?;
    let mut tree = Tree {
        attrs,
        ..Tree::default()
    };
    walk(&open, p, "", sel, &mut tree)?;
    if let Some(d) = sel.drop.iter().find(|d| !tree.dropped.contains(d)) {
        return Err(Error::Key(format!(
            "drop names {d:?}, which {p} does not hold"
        )));
    }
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
