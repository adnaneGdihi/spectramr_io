//! The checks `hdf5_writer::write` makes before its first byte: dataset and attribute names,
//! element types, ranks, chunk shapes, deflate levels and string lengths, as h5py and libhdf5
//! refuse them.

use super::error::{Error, Result};
use super::hdf5_types::type_message;
use super::hdf5_writer::{Attr, Dataset, Storage};
use super::hdf5_writer_chunks::guess_chunk;
use super::hdf5_writer_groups::Tree;

/// The chunk shape h5py would use, checked as h5py and libhdf5 check it.
pub(super) fn chunk_shape(d: &Dataset, given: &Option<Vec<usize>>) -> Result<Vec<u32>> {
    let shape = d.view.shape();
    let chunks = match given {
        None => guess_chunk(shape, d.view.item())?,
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

/// Every check `write` makes before its first byte: names, element types, chunk shapes, levels.
pub fn check(datasets: &[Dataset], attrs: &[(&str, Attr)]) -> Result<()> {
    let names: Vec<&str> = datasets.iter().map(|d| d.name).collect();
    Tree::new(&names)?;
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
            Attr::Text { value, .. } => text_len(name, value.len())?,
            Attr::Texts { values, .. } => {
                for v in values.iter() {
                    text_len(name, v.len())?;
                }
            }
        }
    }
    for d in datasets {
        type_message(d.dtype, d.big)?;
        if d.view.shape().len() > MAX_RANK {
            return Err(Error::Value(format!(
                "dataset {:?} has rank {}; HDF5 holds at most {MAX_RANK} dimensions",
                d.name,
                d.view.shape().len()
            )));
        }
        if let Storage::Chunked { chunks, filters } = &d.storage {
            chunk_shape(d, chunks)?;
            if filters.deflate.is_some_and(|l| l > 9) {
                return Err(Error::Value(format!(
                    "GZIP setting must be an integer from 0-9, not {:?}",
                    filters.deflate
                )));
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
