//! A `.pt` payload as plain values: dicts, lists, tuples, strings, numbers, `None` and tensors,
//! read from the pickle alone. Each tensor is a planned [`PtTensor`] (shape, dtype and storage
//! member checked, nothing read), so the caller decodes them one at a time into arrays it owns;
//! `Out` is `Send`, so the parse can run with the GIL released. An `OrderedDict` is a dict.
//! A storage or a callable as a value is refused, as `pt_list` refuses it. Containers nest at
//! most `MAX_DEPTH` deep and a shared container is expanded at most `MAX_VISITS` values.

use super::error::{Error, Result};
use super::pt_archive::Archive;
use super::pt_list::{MAX_DEPTH, MAX_VISITS};
use super::pt_read::PtTensor;
use super::pt_value::{Key, Val};
use std::path::Path;

#[derive(Debug, PartialEq, Eq)]
pub enum OutKey {
    Str(String),
    Int(i64),
}

pub enum Out {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Out>),
    List(Vec<Out>),
    Dict(Vec<(OutKey, Out)>),
    Tensor(Box<PtTensor>),
}

/// `e` with the file it came from in front of its message; the variant (the Python exception) stays.
pub fn at(path: &Path, e: Error) -> Error {
    let p = path.display();
    match e {
        Error::Io(m) => Error::Io(format!("{p}: {m}")),
        Error::Value(m) => Error::Value(format!("{p}: {m}")),
        Error::Index(m) => Error::Index(format!("{p}: {m}")),
        Error::Key(m) => Error::Key(format!("{p}: {m}")),
        Error::Type(m) => Error::Type(format!("{p}: {m}")),
        Error::Unsupported(m) => Error::Unsupported(format!("{p}: {m}")),
        Error::Runtime(m) => Error::Runtime(format!("{p}: {m}")),
        Error::Overflow(m) => Error::Overflow(format!("{p}: {m}")),
        Error::Skip(m) => Error::Skip(format!("{p}: {m}")),
        Error::MklUnavailable(m) => Error::MklUnavailable(format!("{p}: {m}")),
        Error::Memory(m) => Error::Memory(format!("{p}: {m}")),
    }
}

struct Walk<'a> {
    archive: &'a Archive,
    visits: usize,
    /// Whether a tensor may appear (a meta read refuses one before any storage is planned).
    tensors: bool,
}

fn join(path: &str, seg: &str) -> String {
    if path.is_empty() {
        seg.to_owned()
    } else {
        format!("{path}/{seg}")
    }
}

fn top_dict(root: &Val) -> Result<std::cell::Ref<'_, super::pt_value::Dict>> {
    match root {
        Val::Dict(d) => Ok(d.borrow()),
        other => Err(Error::Value(format!(
            "the file holds a {}, not a dict of entries",
            other.kind()
        ))),
    }
}

/// The root as plain values; with `keys`, a dict of just those top-level entries in that order.
pub fn read(archive: &Archive, keys: Option<&[String]>) -> Result<Out> {
    let mut w = Walk {
        archive,
        visits: 0,
        tensors: true,
    };
    let Some(keys) = keys else {
        return w.go(&archive.root, "", 0);
    };
    let d = top_dict(&archive.root)?;
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        let v = d
            .get(&Key::Str(k.as_str().into()))
            .ok_or_else(|| Error::Key(format!("no top-level entry {k:?}")))?;
        out.push((OutKey::Str(k.clone()), w.go(v, k, 1)?));
    }
    Ok(Out::Dict(out))
}

/// One top-level entry that holds no tensor, read without planning any storage.
pub fn meta(archive: &Archive, key: &str) -> Result<Out> {
    let d = top_dict(&archive.root)?;
    let v = d
        .get(&Key::Str(key.into()))
        .ok_or_else(|| Error::Key(format!("no top-level entry {key:?}")))?;
    let mut w = Walk {
        archive,
        visits: 0,
        tensors: false,
    };
    w.go(v, key, 1)
}

impl Walk<'_> {
    fn go(&mut self, v: &Val, path: &str, depth: usize) -> Result<Out> {
        if depth > MAX_DEPTH {
            return Err(Error::Value(format!(
                "containers nest deeper than {MAX_DEPTH} or are cyclic"
            )));
        }
        self.visits += 1;
        if self.visits > MAX_VISITS {
            return Err(Error::Value(format!(
                "shared containers expand to more than {MAX_VISITS} values"
            )));
        }
        Ok(match v {
            Val::None => Out::None,
            Val::Bool(b) => Out::Bool(*b),
            Val::Int(i) => Out::Int(*i),
            Val::Float(f) => Out::Float(*f),
            Val::Str(s) => Out::Str(s.to_string()),
            Val::Bytes(b) => Out::Bytes(b.to_vec()),
            Val::Tensor(t) if self.tensors => Out::Tensor(Box::new(PtTensor::plan(
                self.archive,
                t,
                path.to_owned(),
                &[],
            )?)),
            Val::Tensor(_) => {
                return Err(Error::Value(format!(
                    "{path:?} holds a tensor; a meta read takes entries without one \
                     (read_pt reads a tensor, read_pt_dict a whole payload)"
                )));
            }
            Val::Dict(d) => {
                let d = d.borrow();
                let mut out = Vec::with_capacity(d.entries.len());
                for (k, x) in &d.entries {
                    let (key, seg) = match k {
                        Key::Str(s) => (OutKey::Str(s.to_string()), s.to_string()),
                        Key::Int(i) => (OutKey::Int(*i), i.to_string()),
                    };
                    out.push((key, self.go(x, &join(path, &seg), depth + 1)?));
                }
                Out::Dict(out)
            }
            Val::List(l) => Out::List(self.items(&l.borrow(), path, depth)?),
            Val::Tuple(t) => Out::Tuple(self.items(t, path, depth)?),
            Val::Storage(_) | Val::Callable(_) => {
                return Err(Error::Value(format!(
                    "a {} value under {path:?} is not part of a tensor container",
                    v.kind()
                )));
            }
        })
    }

    fn items(&mut self, items: &[Val], path: &str, depth: usize) -> Result<Vec<Out>> {
        items
            .iter()
            .enumerate()
            .map(|(i, x)| self.go(x, &join(path, &i.to_string()), depth + 1))
            .collect()
    }
}
