//! The variables of a MATLAB `.mat` file without reading any data: `scipy.io.whosmat`'s
//! `(name, shape, class)` for v5, and the same triple for v7.3 from the HDF5 attributes
//! (`whosmat` itself refuses v7.3). Shapes are MATLAB's dims in both; a v7.3 dataset is stored
//! transposed, so its dataspace is reversed. The class is the MAT v5 class name, `logical` for a
//! flagged `uint8`.
//!
//! Peak memory: one matrix header per variable. A v7.3 variable that is not a scalar struct, a
//! sparse matrix or a dataset carrying `MATLAB_class` raises, naming the variable and the field.

use super::error::{Error, Result};
use super::hdf5::{self, Open};
use super::hdf5_data::{self, Dim};
use super::hdf5_list;
use super::mat5::walk;
use super::reader::Attr;
use super::staged;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub struct Var {
    pub name: String,
    pub shape: Vec<usize>,
    pub class: String,
}

/// `scipy.io.matlab._mio5_params.mclass_info`.
fn class_name(class: u8) -> &'static str {
    match class {
        1 => "cell",
        2 => "struct",
        3 => "object",
        4 => "char",
        5 => "sparse",
        6 => "double",
        7 => "single",
        8 => "int8",
        9 => "uint8",
        10 => "int16",
        11 => "uint16",
        12 => "int32",
        13 => "uint32",
        14 => "int64",
        15 => "uint64",
        16 => "function",
        17 => "opaque",
        _ => "unknown",
    }
}

pub fn list_variables(path: &Path) -> Result<Vec<Var>> {
    let file = staged::open(path)?;
    let mut head = [0u8; 128];
    let n = file.read_at(&mut head, 0)?;
    if head[..n].starts_with(b"MATLAB 7.3 MAT-file") {
        let p = path
            .to_str()
            .ok_or_else(|| Error::Value("path is not valid UTF-8".into()))?;
        return v73(p);
    }
    if !head[..n].starts_with(b"MATLAB 5.0 MAT-file") {
        return Err(Error::Value(format!(
            "{}: not a MATLAB v5 or v7.3 .mat file",
            path.display()
        )));
    }
    let big = match head.get(126..128) {
        Some(b"IM") => false,
        Some(b"MI") => true,
        _ => {
            return Err(Error::Value(format!(
                "{}: MAT v5 endian indicator is neither IM nor MI",
                path.display()
            )));
        }
    };
    let mut out = Vec::new();
    walk(&file, file.metadata()?.len(), big, |f| {
        let m = f.m;
        let class = if m.logical {
            "logical"
        } else {
            class_name(m.class)
        };
        // A MATLAB 7 function workspace has no name (scipy's spelling).
        let name = if m.name.is_empty() {
            "__function_workspace__".to_string()
        } else {
            m.name
        };
        out.push(Var {
            name,
            shape: chars_as_strings(class, m.dims),
            class: class.to_string(),
        });
        true
    })?;
    Ok(out)
}

/// `whosmat` reports a char array without its character axis.
fn chars_as_strings(class: &str, mut shape: Vec<usize>) -> Vec<usize> {
    if class == "char" {
        shape.pop();
    }
    shape
}

fn text(a: &Attr) -> Option<String> {
    match a {
        Attr::Str(s) => Some(s.clone()),
        Attr::Bytes(b) => Some(String::from_utf8_lossy(b).into_owned()),
        _ => None,
    }
}

fn number(a: &Attr) -> Option<u64> {
    let Attr::Scalar(_, b) = a else { return None };
    let mut w = [0u8; 8];
    w.get_mut(..b.len())?.copy_from_slice(b);
    Some(u64::from_le_bytes(w))
}

fn attr_of(open: &Open, path: &str, name: &str) -> Result<Option<Attr>> {
    match hdf5_list::attrs(open, path)? {
        Attr::Dict(d) => Ok(d.into_iter().find(|(k, _)| k == name).map(|(_, v)| v)),
        _ => Ok(None),
    }
}

fn reversed(shape: &[u64]) -> Vec<usize> {
    shape.iter().rev().map(|&n| n as usize).collect()
}

fn v73(path: &str) -> Result<Vec<Var>> {
    let open = hdf5::open_probe(path)?;
    let mut out = Vec::new();
    for m in hdf5_list::members(&open, "/")? {
        if m.name == "#refs#" || m.name == "#subsystem#" {
            continue;
        }
        let at = |field: &str| format!("{path}: variable {:?}: {field}", m.name);
        let class = attr_of(&open, &m.name, "MATLAB_class")?
            .and_then(|a| text(&a))
            .ok_or_else(|| Error::Value(at("no MATLAB_class attribute")))?;
        let sparse = attr_of(&open, &m.name, "MATLAB_sparse")?.and_then(|a| number(&a));
        let shape = if m.group {
            group_shape(&open, &m.name, &class, sparse).map_err(|e| match e {
                Error::Unsupported(f) => Error::Unsupported(at(&f)),
                e => e,
            })?
        } else if attr_of(&open, &m.name, "MATLAB_empty")?.is_some() {
            empty_dims(&open, path, &m.name, &m.shape)?
        } else {
            reversed(&m.shape)
        };
        let class = if sparse.is_some() {
            "sparse".into()
        } else {
            class
        };
        let shape = chars_as_strings(&class, shape);
        out.push(Var {
            name: m.name,
            shape,
            class,
        });
    }
    Ok(out)
}

/// A group is a scalar struct (every field carries its own `MATLAB_class`) or a sparse matrix.
fn group_shape(open: &Open, name: &str, class: &str, sparse: Option<u64>) -> Result<Vec<usize>> {
    let members = hdf5_list::members(open, name)?;
    if let Some(rows) = sparse {
        let jc = members.iter().find(|m| m.name == "jc");
        let jc = jc.ok_or_else(|| Error::Unsupported("sparse group without jc".into()))?;
        return Ok(vec![
            rows as usize,
            jc.shape
                .first()
                .map_or(0, |&n| n as usize)
                .saturating_sub(1),
        ]);
    }
    if class != "struct" {
        return Err(Error::Unsupported(format!("a group of class {class:?}")));
    }
    for m in &members {
        let field = format!("{name}/{}", m.name);
        if attr_of(open, &field, "MATLAB_class")?.is_none() {
            return Err(Error::Unsupported(format!(
                "struct array (field {:?} has no MATLAB_class)",
                m.name
            )));
        }
    }
    Ok(vec![1, 1])
}

/// An empty variable stores its dims as a uint64 vector.
fn empty_dims(open: &Open, path: &str, name: &str, shape: &[u64]) -> Result<Vec<usize>> {
    let plan = open.plan(path, Some(name))?;
    let n = shape.first().copied().unwrap_or(0);
    let mut raw = vec![0u8; plan.elem.size() * n as usize];
    let whole = [Dim { start: 0, count: n }];
    hdf5_data::read(&open.file, open.id, &plan, &whole, &mut raw)?;
    let size = plan.elem.size();
    Ok(raw
        .chunks_exact(size)
        .map(|c| {
            let mut w = [0u8; 8];
            w[..size.min(8)].copy_from_slice(&c[..size.min(8)]);
            u64::from_le_bytes(w) as usize
        })
        .collect())
}

#[cfg(test)]
#[path = "mat_list_tests.rs"]
mod tests;
