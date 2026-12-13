//! Which dataset of an HDF5 file is "the tensor": the owner's `_resolve_h5_tensor_key`. A file
//! with one root member is read through it, else the first preferred key that is a root member
//! wins, else the choice is ambiguous and raises naming every key.
//!
//! The keys are `list(h5py.File(path).keys())`: the root's groups and datasets in h5py's order
//! (`hdf5_list::members`), so a group counts as a key, and a lone group is returned as the
//! lone key, as the owner does. A dangling soft link or external link is not listed here and is
//! listed by h5py (`hdf5_list.rs` pins that).

use super::error::{Error, Result};
use super::hdf5::{Open, open_probe};
use super::hdf5_list::members;
use std::path::Path;

/// The root member names of the file at `path`, in h5py's order.
pub fn list_keys(path: &Path) -> Result<Vec<String>> {
    if !path.exists() {
        return Err(Error::Io(format!(
            "{}: No such file or directory",
            path.display()
        )));
    }
    let open: std::sync::Arc<Open> = open_probe(&path.to_string_lossy())?;
    Ok(members(&open, "/")?.into_iter().map(|m| m.name).collect())
}

/// Python's `repr` of a `str` list, as the owner's message prints it.
fn py_list(items: &[String]) -> String {
    let one = |s: &String| match (s.contains('\''), s.contains('"')) {
        (true, false) => format!("\"{}\"", s.replace('\\', "\\\\")),
        _ => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
    };
    format!("[{}]", items.iter().map(one).collect::<Vec<_>>().join(", "))
}

/// The key to read among `keys`, given the caller's `preferences` in order.
pub fn resolve(path: &Path, keys: &[String], preferences: &[String]) -> Result<String> {
    if let [only] = keys {
        return Ok(only.clone());
    }
    if let Some(k) = preferences.iter().find(|k| keys.contains(k)) {
        return Ok(k.clone());
    }
    let wanted = if preferences.is_empty() {
        "None".to_owned()
    } else {
        py_list(preferences)
    };
    Err(Error::Value(format!(
        "{} holds {} datasets {} and none of the requested keys {wanted} is present; refusing to \
         guess which one is the tensor.",
        path.display(),
        keys.len(),
        py_list(keys)
    )))
}

/// [`list_keys`] then [`resolve`].
pub fn resolve_key(path: &Path, preferences: &[String]) -> Result<String> {
    resolve(path, &list_keys(path)?, preferences)
}
