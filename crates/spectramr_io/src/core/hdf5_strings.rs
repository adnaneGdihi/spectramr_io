//! A non-scalar string dataset, as h5py's `f[key][()]` hands it back: an `S{n}` array for a
//! fixed-length type, an object array of `bytes` for a variable-length one. The scalar case
//! stays with `hdf5_list::string_bytes`. Host-only file I/O.
//!
//! Peak memory: the dataset's reference or element bytes plus one copy of the strings.

use super::hdf5::{Error, Open, Result, fmt_err, not_found};
use super::reader::Attr;
use hdf5_reader::{Datatype, StringSize, VarLenKind};

fn key_of(key: &str) -> String {
    key.split('/')
        .filter(|c| !c.is_empty())
        .collect::<Vec<_>>()
        .join("/")
}

/// `None` for a scalar dataset (read it with `string_bytes`), else the array of strings.
pub fn string_array(open: &Open, key: &str) -> Result<Option<Attr>> {
    let ds = open
        .h5()
        .dataset(&key_of(key))
        .map_err(|e| match not_found(&e) {
            true => Error::Key(format!("no dataset '{key}'")),
            false => fmt_err(e),
        })?;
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
            let one = |r: &[u8]| -> Result<Vec<u8>> {
                let mut b = ds.resolve_vlen_reference_bytes(r, 1).map_err(fmt_err)?;
                // A variable-length value ends at its first NUL, as libhdf5's C string does.
                if let Some(i) = b.iter().position(|&c| c == 0) {
                    b.truncate(i);
                }
                Ok(b)
            };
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
        items,
    }))
}
