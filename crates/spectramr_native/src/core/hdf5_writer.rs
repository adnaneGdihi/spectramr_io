//! The HDF5 subset the owners write with h5py, hand-written on the reader's own definitions
//! (`hdf5_types`, `hdf5_filters`, `hdf5_reader`'s checksum and filter ids): datasets at h5py
//! paths (intermediate groups created, `hdf5_writer_groups`), in either byte order, contiguous
//! (`create_dataset(key, data=a)`) or chunked with shuffle and deflate (h5py's guessed chunks
//! unless given), and root attributes: `str`/`bytes` strings and numeric scalars or arrays. Data
//! is streamed from the strided view first, metadata follows, and the superblock is written last.
//!
//! Peak memory: one stream chunk (`publish::BUF`) for contiguous data, `threads` chunks for
//! chunked data, and the metadata.

use super::dtype::DType;
use super::error::{Error, Result};
use super::hdf5_types::{type_message, vlen_string_message};
use super::hdf5_writer_chunks::{guess_chunk, write_btree, write_chunks};
use super::hdf5_writer_groups::Tree;
use super::hdf5_writer_meta::{
    Header, SUPERBLOCK_LEN, UNDEF, chunked_layout, contiguous_layout, heap, pipeline, superblock,
};
use super::publish::{BUF, Counted, write_err};
use super::strided::View;
use std::io::{Seek, SeekFrom, Write};

pub use super::hdf5_writer_chunks::Filters;

/// How a dataset is stored.
#[derive(Clone)]
pub enum Storage {
    Contiguous,
    /// `chunks: None` takes h5py's guess for the shape and element size.
    Chunked {
        chunks: Option<Vec<usize>>,
        filters: Filters,
    },
}

pub struct Dataset<'a> {
    pub name: &'a str,
    pub view: &'a View<'a>,
    pub dtype: DType,
    /// The view's bytes are big-endian (written as they are, under a big-endian type).
    pub big: bool,
    pub storage: Storage,
}

/// A root attribute's value as h5py stores it.
pub enum Attr<'a> {
    /// A variable-length string: `str` (UTF-8) or `bytes` (ASCII).
    Text { value: &'a [u8], utf8: bool },
    /// A 1-D array of variable-length strings (h5py's `attrs[k] = ["a", "b"]`).
    Texts { values: &'a [Vec<u8>], utf8: bool },
    /// A numeric scalar (`shape` empty) or array, its bytes in C order.
    Data {
        dtype: DType,
        big: bool,
        shape: &'a [usize],
        bytes: &'a [u8],
    },
}

/// The chunk shape h5py would use, checked as h5py and libhdf5 check it.
fn chunk_shape(d: &Dataset, given: &Option<Vec<usize>>) -> Result<Vec<u32>> {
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

fn write_data<W: Write>(c: &mut Counted<W>, d: &Dataset, threads: usize) -> Result<Header> {
    let view = d.view;
    let dtype = type_message(d.dtype, d.big)?;
    let (layout, pipe) = match &d.storage {
        Storage::Contiguous => {
            let size = (view.len() * view.item()) as u64;
            let addr = if size == 0 { UNDEF } else { c.n };
            view.stream(c, BUF, |_| {})
                .map_err(write_err("dataset data"))?;
            (contiguous_layout(addr, size), Vec::new())
        }
        Storage::Chunked { chunks, filters } => {
            let dims = chunk_shape(d, chunks)?;
            let usize_dims: Vec<usize> = dims.iter().map(|&x| x as usize).collect();
            let mut pos = c.n;
            let entries = write_chunks(c, &mut pos, view, &usize_dims, *filters, threads)?;
            let root = write_btree(c, &mut pos, &entries, &usize_dims)?;
            let item = view.item() as u32;
            let shuffle = filters.shuffle.then_some(item);
            (
                chunked_layout(root, &dims, item),
                pipeline(shuffle, filters.deflate),
            )
        }
    };
    Header::dataset(view.shape(), &dtype, &layout, &pipe)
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
pub(super) fn text_len(name: &str, n: usize) -> Result<()> {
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

/// Write `datasets` (h5py paths: intermediate groups created) and the root `attrs` as one file.
pub fn write<W: Write + Seek>(
    out: W,
    datasets: &[Dataset],
    attrs: &[(&str, Attr)],
    threads: usize,
) -> Result<()> {
    write_with(
        out,
        &Contents {
            datasets,
            strings: &[],
            attrs,
            object_attrs: &[],
        },
        threads,
    )
}

/// A scalar variable-length string dataset (`f[name] = "..."`): its bytes and whether `str` (UTF-8).
pub struct Text<'a> {
    pub name: &'a str,
    pub value: &'a [u8],
    pub utf8: bool,
}

/// Everything one file holds: arrays, scalar string datasets, root and per-object attributes.
pub struct Contents<'a> {
    pub datasets: &'a [Dataset<'a>],
    pub strings: &'a [Text<'a>],
    pub attrs: &'a [(&'a str, Attr<'a>)],
    /// Attributes of the dataset or string dataset of that name.
    pub object_attrs: &'a [(&'a str, Vec<(&'a str, Attr<'a>)>)],
}

/// The attributes `list` into `h`, each text value at the next heap index from `next`.
fn put_attrs(h: &mut Header, list: &[(&str, Attr)], heap_at: u64, next: &mut u32) -> Result<()> {
    for (name, a) in list {
        match a {
            Attr::Text { value, utf8 } => {
                // An empty string is stored as length 0 with no heap object, as libhdf5 does.
                let at = match value.is_empty() {
                    true => (0, 0, 0),
                    false => {
                        *next += 1;
                        (value.len() as u32, heap_at, *next)
                    }
                };
                h.str_attribute(name, &vlen_string_message(*utf8), at)?;
            }
            Attr::Texts { values, utf8 } => {
                let mut data = Vec::with_capacity(16 * values.len());
                for v in values.iter() {
                    let at = match v.is_empty() {
                        true => (0u32, 0u64, 0u32),
                        false => {
                            *next += 1;
                            (v.len() as u32, heap_at, *next)
                        }
                    };
                    data.extend(at.0.to_le_bytes());
                    data.extend(at.1.to_le_bytes());
                    data.extend(at.2.to_le_bytes());
                }
                h.attribute(name, &vlen_string_message(*utf8), &[values.len()], &data)?
            }
            Attr::Data {
                dtype,
                big,
                shape,
                bytes,
            } => h.attribute(name, &type_message(*dtype, *big)?, shape, bytes)?,
        }
    }
    Ok(())
}

fn texts<'a>(list: &'a [(&str, Attr)]) -> impl Iterator<Item = &'a [u8]> {
    list.iter()
        .flat_map(|(_, a)| match a {
            Attr::Text { value, .. } => std::slice::from_ref(value).to_vec(),
            Attr::Texts { values, .. } => values.iter().map(Vec::as_slice).collect(),
            Attr::Data { .. } => Vec::new(),
        })
        .filter(|v| !v.is_empty())
}

/// [`write`] of a whole [`Contents`]. Heap order: root attributes, each object's attributes
/// (in `object_attrs` order), then the string datasets' values.
pub fn write_with<W: Write + Seek>(out: W, f: &Contents, threads: usize) -> Result<()> {
    check(f.datasets, f.attrs)?;
    let mut names: Vec<&str> = f.datasets.iter().map(|d| d.name).collect();
    names.extend(f.strings.iter().map(|t| t.name));
    let tree = Tree::new(&names)?;
    for (owner, list) in f.object_attrs {
        if !names.contains(owner) {
            return Err(Error::Key(format!(
                "attributes for {owner:?}, which is not written"
            )));
        }
        check(&[], list)?;
    }
    for t in f.strings {
        text_len(t.name, t.value.len())?;
    }
    let mut c = Counted::new(out);
    c.write_all(&[0u8; SUPERBLOCK_LEN])
        .map_err(write_err("superblock"))?;
    let mut headers = Vec::with_capacity(names.len());
    for d in f.datasets {
        headers.push(write_data(&mut c, d, threads)?);
    }
    let mut stored: Vec<&[u8]> = texts(f.attrs).collect();
    for (_, list) in f.object_attrs {
        stored.extend(texts(list));
    }
    let first_string = stored.len() as u32;
    stored.extend(f.strings.iter().map(|t| t.value).filter(|v| !v.is_empty()));
    if stored.len() >= usize::from(u16::MAX) {
        return Err(Error::Value(format!(
            "{} heap strings exceed 65534",
            stored.len()
        )));
    }
    let heap_at = c.n;
    if !stored.is_empty() {
        c.write_all(&heap(&stored))
            .map_err(write_err("global heap"))?;
    }
    let mut index = first_string;
    for t in f.strings {
        let at = match t.value.is_empty() {
            true => (0u32, 0u64, 0u32),
            false => {
                index += 1;
                (t.value.len() as u32, heap_at, index)
            }
        };
        let addr = c.n;
        let mut r = at.0.to_le_bytes().to_vec();
        r.extend(at.1.to_le_bytes());
        r.extend(at.2.to_le_bytes());
        c.write_all(&r).map_err(write_err("string dataset"))?;
        let vtype = vlen_string_message(t.utf8);
        headers.push(Header::dataset(
            &[],
            &vtype,
            &contiguous_layout(addr, 16),
            &[],
        )?);
    }
    let mut next = 0u32;
    let mut root = Header::default();
    put_attrs(&mut root, f.attrs, heap_at, &mut next)?;
    for (owner, list) in f.object_attrs {
        let k = names
            .iter()
            .position(|n| n == owner)
            .expect("checked above");
        headers[k].attribute_info()?;
        put_attrs(&mut headers[k], list, heap_at, &mut next)?;
    }
    let mut addrs = Vec::with_capacity(headers.len());
    for h in headers {
        addrs.push(c.n);
        c.write_all(&h.finish()?)
            .map_err(write_err("object header"))?;
    }
    let links = tree.write(&mut c, &addrs)?;
    let mut group = Header::group(&links, !f.attrs.is_empty())?;
    group.append(root);
    let root_at = c.n;
    c.write_all(&group.finish()?)
        .map_err(write_err("root group"))?;
    let eof = c.n;
    let mut out = c.inner;
    out.seek(SeekFrom::Start(0))
        .map_err(write_err("superblock"))?;
    out.write_all(&superblock(eof, root_at))
        .map_err(write_err("superblock"))?;
    out.flush().map_err(write_err("file"))
}

#[cfg(test)]
#[path = "hdf5_writer_tests.rs"]
mod tests;
