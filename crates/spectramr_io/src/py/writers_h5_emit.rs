//! The copy-through engine of `rewrite_h5` and `append_h5`: read the source file whole
//! (`core/hdf5_copy.rs`), apply the request (drop, replace, add, attributes, groups) and write
//! one file through `core/hdf5_writer.rs`, published through `core/publish.rs`.

use super::core::dtype::DType;
use super::core::hdf5_copy::{Owned, Selection, Tree, Value, read_tree};
use super::core::hdf5_writer::{self, Attr, Contents, Dataset, Extra, Storage, Text};
use super::core::publish::publish;
use super::core::strided::View;
use super::plane::err;
use super::writers_h5::item;
use super::writers_h5_attrs::{AttrValue, attr_values, string_values};
use super::writers_h5_build::{array_view, attr_of, from_item, thread_count, typed_views};
use super::writers_h5_opts::{filters, parse_chunks, parse_groups, storage};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub(super) struct Options<'a, 'py> {
    pub compression: Option<&'a str>,
    pub compression_opts: Option<&'a Bound<'py, PyAny>>,
    pub shuffle: bool,
    pub chunks: Option<&'a Bound<'py, PyAny>>,
    pub threads: Option<&'a Bound<'py, PyAny>>,
}

pub(super) enum Mode {
    Replace,
    Add,
}

/// What one `rewrite_h5` / `append_h5` call was asked.
pub(super) struct Request<'a, 'py> {
    pub mode: Mode,
    pub drop_prefix: Vec<String>,
    pub drop: Vec<String>,
    pub arrays: &'a Bound<'py, PyDict>,
    pub attrs: Option<&'a Bound<'py, PyDict>>,
    pub strings: Option<&'a Bound<'py, PyDict>>,
    pub dataset_attrs: Option<&'a Bound<'py, PyDict>>,
    pub groups: Option<&'a Bound<'py, PyAny>>,
}

/// The existing node `k` is, lies below or lies above, if any: a path's ancestors are looked up,
/// and every node's ancestors are collected once.
fn clash<'a>(k: &str, names: &HashSet<&'a str>, above: &HashSet<&'a str>) -> Option<&'a str> {
    let mut prefix = k.len();
    while let Some(at) = k[..prefix].rfind('/') {
        prefix = at;
        if let Some(n) = names.get(&k[..prefix]) {
            return Some(n);
        }
    }
    names.get(k).or_else(|| above.get(k)).copied()
}

pub(super) fn emit(
    py: Python<'_>,
    (src, dst): (Option<&Path>, &Path),
    r: &Request<'_, '_>,
    o: &Options<'_, '_>,
) -> PyResult<Vec<String>> {
    let f = filters(o.compression, o.compression_opts, o.shuffle)?;
    let chunks = parse_chunks(o.chunks, r.arrays)?;
    let threads = thread_count(o.threads)?;
    let (owned_texts, fixed) = string_values(py, r.strings)?;
    let mut items: Vec<(String, Bound<'_, PyAny>)> = r
        .arrays
        .iter()
        .map(|(k, v)| Ok((k.extract::<String>()?, v)))
        .collect::<PyResult<_>>()?;
    items.extend(fixed);
    let names: Vec<&str> = items.iter().map(|(k, _)| k.as_str()).collect();
    let replace: &[&str] = if matches!(r.mode, Mode::Replace) {
        &names
    } else {
        &[]
    };
    let (drop_prefix, drop) = (&r.drop_prefix, &r.drop);
    let tree = match src.filter(|p| p.exists()) {
        Some(p) => py
            .detach(|| {
                read_tree(
                    p,
                    &Selection {
                        drop_prefix,
                        drop,
                        replace,
                    },
                )
            })
            .map_err(err)?,
        None if matches!(r.mode, Mode::Replace) => {
            return Err(err(super::core::error::Error::Io(format!(
                "{}: No such file or directory",
                src.map_or_else(String::new, |p| p.display().to_string())
            ))));
        }
        None => Tree::default(),
    };
    if matches!(r.mode, Mode::Add) {
        let node_names: HashSet<&str> = tree.nodes.iter().map(|n| n.name.as_str()).collect();
        let mut above: HashSet<&str> = HashSet::new();
        for n in &node_names {
            let mut end = n.len();
            while let Some(at) = n[..end].rfind('/') {
                end = at;
                above.insert(&n[..end]);
            }
        }
        let new = names
            .iter()
            .copied()
            .chain(owned_texts.iter().map(|t| t.0.as_str()));
        for k in new {
            if let Some(n) = clash(k, &node_names, &above) {
                return Err(PyValueError::new_err(format!(
                    "{k:?} clashes with the existing {n:?}; append adds new datasets only"
                )));
            }
        }
    }
    let mut stored = Vec::with_capacity(items.len());
    for (k, v) in &items {
        stored.push((item(py, k, v)?, storage(k, &chunks, f)));
    }
    let views: Vec<Option<View<'_>>> = tree
        .nodes
        .iter()
        .map(array_view)
        .collect::<Result<_, _>>()
        .map_err(err)?;
    let new_views = typed_views(&stored)?;
    let mut datasets: Vec<Dataset> = Vec::new();
    let mut extras: Vec<Extra> = Vec::new();
    let mut texts: Vec<Text> = Vec::new();
    let mut group_names: Vec<&str> = Vec::new();
    let new_at: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(i, (n, _))| (n.as_str(), i))
        .collect();
    for (n, view) in tree.nodes.iter().zip(&views) {
        let max = n.max.as_deref();
        match (&n.value, view) {
            (Value::Array { dtype, storage, .. }, Some(v)) => {
                datasets.push(Dataset {
                    name: &n.name,
                    view: v,
                    dtype: *dtype,
                    big: false,
                    storage: storage.clone(),
                });
                extras.extend(max.map(|m| Extra {
                    name: &n.name,
                    ty: None,
                    vlen: &[],
                    max_shape: Some(m),
                }));
            }
            (Value::Raw { ty, storage, .. }, Some(v)) => {
                datasets.push(Dataset {
                    name: &n.name,
                    view: v,
                    dtype: DType::U8,
                    big: false,
                    storage: storage.clone(),
                });
                extras.push(Extra {
                    name: &n.name,
                    ty: Some(ty.clone()),
                    vlen: &[],
                    max_shape: max,
                });
            }
            (Value::Text(value, utf8), _) => texts.push(Text {
                name: &n.name,
                value,
                utf8: *utf8,
            }),
            (Value::Group, _) => group_names.push(&n.name),
            _ => {
                let i = new_at[n.name.as_str()];
                let (name, entry, view) = (&n.name, &stored[i], &new_views[i]);
                datasets.push(from_item(name, entry, view, None, &mut extras));
            }
        }
    }
    if matches!(r.mode, Mode::Add) {
        for (i, (k, _)) in items.iter().enumerate() {
            datasets.push(from_item(k, &stored[i], &new_views[i], None, &mut extras));
        }
        texts.extend(owned_texts.iter().map(|(k, v, utf8)| Text {
            name: k,
            value: v,
            utf8: *utf8,
        }));
    }
    let (new_groups, group_attrs) = parse_groups(py, r.groups)?;
    group_names.extend(new_groups.iter().map(String::as_str));
    let user: Vec<AttrValue> = attr_values(py, r.attrs)?;
    let user_names: HashSet<&str> = user.iter().map(|u| u.attr().0).collect();
    let mut pairs: Vec<(&str, Attr)> = tree
        .attrs
        .iter()
        .filter(|a| !user_names.contains(a.name()))
        .map(attr_of)
        .collect();
    pairs.extend(user.iter().map(AttrValue::attr));
    let mut user_objects: Vec<(String, Vec<AttrValue>)> = Vec::new();
    for (k, v) in r.dataset_attrs.into_iter().flat_map(|d| d.iter()) {
        user_objects.push((k.extract()?, attr_values(py, Some(v.cast::<PyDict>()?))?));
    }
    user_objects.extend(group_attrs);
    let mut new_by: HashMap<&str, Vec<&AttrValue>> = HashMap::new();
    for (k, vs) in &user_objects {
        new_by.entry(k.as_str()).or_default().extend(vs);
    }
    let old_by: HashMap<&str, &[Owned]> = tree
        .nodes
        .iter()
        .filter(|n| !n.attrs.is_empty())
        .map(|n| (n.name.as_str(), n.attrs.as_slice()))
        .collect();
    let mut owners: Vec<&str> = old_by.keys().copied().collect();
    owners.extend(new_by.keys().filter(|k| !old_by.contains_key(*k)));
    let per_object: Vec<(&str, Vec<(&str, Attr)>)> = owners
        .iter()
        .map(|&owner| {
            let new = new_by.get(owner).map_or(&[][..], Vec::as_slice);
            let taken: HashSet<&str> = new.iter().map(|u| u.attr().0).collect();
            let mut list: Vec<(&str, Attr)> = old_by
                .get(owner)
                .into_iter()
                .flat_map(|o| o.iter())
                .filter(|a| !taken.contains(a.name()))
                .map(attr_of)
                .collect();
            list.extend(new.iter().map(|u| u.attr()));
            (owner, list)
        })
        .collect();
    let contents = Contents {
        datasets: &datasets,
        strings: &texts,
        attrs: &pairs,
        object_attrs: &per_object,
        groups: &group_names,
        extras: &extras,
        ..Contents::default()
    };
    let plan = hdf5_writer::plan(&contents).map_err(err)?;
    py.detach(|| publish(dst, |out| hdf5_writer::write_plan(out, &plan, threads)))
        .map_err(err)?;
    Ok(tree.dropped)
}
