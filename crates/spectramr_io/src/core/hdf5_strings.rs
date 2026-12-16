//! A non-scalar string dataset, as h5py's `f[key][()]` hands it back: an `S{n}` array for a
//! fixed-length type, an object array of `bytes` for a variable-length one. The scalar case
//! stays with `hdf5_list::string_bytes`. Host-only file I/O.
//!
//! Peak memory: the dataset's reference or element bytes plus one copy of the strings.

use super::hdf5::{Error, Open, Result, fmt_err};
use super::hdf5_list::{dataset_of, vlen_text};
use super::reader::Attr;
use hdf5_reader::{Datatype, StringSize, VarLenKind};

/// `None` for a scalar dataset (read it with `string_bytes`), else the array of strings.
pub fn string_array(open: &Open, key: &str) -> Result<Option<Attr>> {
    let ds = dataset_of(open, key)?;
    let fixed = match ds.dtype() {
        Datatype::String {
            size: StringSize::Fixed(n),
            ..
        } => Some((*n as usize).max(1)),
        Datatype::String { .. }
        | Datatype::VarLen {
            kind: VarLenKind::String,
            ..
        } => None,
        dt => {
            return Err(Error::Unsupported(format!(
                "'{key}' is not a string dataset ({dt:?})"
            )));
        }
    };
    if ds.shape().is_empty() {
        return Ok(None);
    }
    let shape: Vec<usize> = ds.shape().iter().map(|&n| n as usize).collect();
    let count: usize = shape.iter().product();
    let raw = if count == 0 {
        Vec::new()
    } else {
        ds.read_raw_bytes().map_err(fmt_err)?
    };
    let items = match fixed {
        Some(n) => {
            if raw.len() < count * n {
                return Err(Error::Io(format!("'{key}' string data is short")));
            }
            raw.chunks_exact(n)
                .take(count)
                .map(<[u8]>::to_vec)
                .collect()
        }
        None if count == 0 => Vec::new(),
        None => {
            let step = raw.len() / count;
            let one = |r: &[u8]| vlen_text(&ds, r);
            raw.chunks_exact(step.max(1))
                .take(count)
                .map(one)
                .collect::<Result<_>>()?
        }
    };
    Ok(Some(Attr::Strs {
        shape,
        width: fixed,
        text: false,
        padding: None,
        items,
    }))
}
