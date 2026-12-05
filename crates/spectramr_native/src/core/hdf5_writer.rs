//! The HDF5 subset the owners write with h5py, hand-written on the reader's own definitions
//! (`hdf5_types`, `hdf5_filters`, `hdf5_reader`'s checksum and filter ids): datasets in the root
//! group, contiguous (`create_dataset(key, data=a)`) or chunked with shuffle and deflate
//! (h5py's guessed chunks unless given), and `str` attributes on the root. Data is streamed
//! from the strided view first, metadata follows, and the superblock is written last.
//!
//! Peak memory: one stream chunk (`publish::BUF`) for contiguous data, `threads` chunks for
//! chunked data, and the metadata.

use super::dtype::DType;
use super::error::{Error, Result};
use super::hdf5_types::{type_message, vlen_utf8_message};
use super::hdf5_writer_chunks::{guess_chunk, write_btree, write_chunks};
use super::hdf5_writer_meta::{
    Header, SUPERBLOCK_LEN, UNDEF, chunked_layout, contiguous_layout, heap, pipeline, superblock,
};
use super::publish::BUF;
use super::strided::View;
use std::collections::HashSet;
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
    pub storage: Storage,
}

/// The h5py checks on a dataset name: one level of the root group, no intermediate groups.
fn check_name(name: &str, seen: &mut HashSet<String>) -> Result<()> {
    if name.is_empty() || name == "." || name.contains('/') {
        return Err(Error::Value(format!(
            "dataset name {name:?}: only plain names in the root group are written"
        )));
    }
    if !seen.insert(name.to_owned()) {
        return Err(Error::Value(format!("dataset name {name:?} given twice")));
    }
    Ok(())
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

struct Counted<W> {
    out: W,
    pos: u64,
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.out.write(buf)?;
        self.pos += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.out.flush()
    }
}

fn io(what: &'static str) -> impl Fn(std::io::Error) -> Error {
    move |e| Error::Io(format!("writing {what}: {e}"))
}

/// Data of one dataset, then its B-tree when chunked; returns its object header.
fn write_data<W: Write>(c: &mut Counted<W>, d: &Dataset, threads: usize) -> Result<Header> {
    let view = d.view;
    let dtype = type_message(d.dtype)?;
    let (layout, pipe) = match &d.storage {
        Storage::Contiguous => {
            let size = (view.len() * view.item()) as u64;
            let addr = if size == 0 { UNDEF } else { c.pos };
            view.stream(c, BUF, |_| {}).map_err(io("dataset data"))?;
            (contiguous_layout(addr, size), Vec::new())
        }
        Storage::Chunked { chunks, filters } => {
            let dims = chunk_shape(d, chunks)?;
            let usize_dims: Vec<usize> = dims.iter().map(|&x| x as usize).collect();
            let mut pos = c.pos;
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

/// Every check `write` makes before its first byte: names, element types, chunk shapes, levels.
pub fn check(datasets: &[Dataset], attrs: &[(&str, &str)]) -> Result<()> {
    let mut seen = HashSet::new();
    for d in datasets {
        check_name(d.name, &mut seen)?;
        type_message(d.dtype)?;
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

/// Write `datasets` and the root `attrs` (h5py `str` attributes) as one HDF5 file.
pub fn write<W: Write + Seek>(
    out: W,
    datasets: &[Dataset],
    attrs: &[(&str, &str)],
    threads: usize,
) -> Result<()> {
    check(datasets, attrs)?;
    let mut c = Counted { out, pos: 0 };
    c.write_all(&[0u8; SUPERBLOCK_LEN])
        .map_err(io("superblock"))?;
    let mut headers = Vec::with_capacity(datasets.len());
    for d in datasets {
        headers.push(write_data(&mut c, d, threads)?);
    }
    let values: Vec<&[u8]> = attrs.iter().map(|(_, v)| v.as_bytes()).collect();
    let stored: Vec<&[u8]> = values.iter().copied().filter(|v| !v.is_empty()).collect();
    let heap_at = c.pos;
    if !stored.is_empty() {
        c.write_all(&heap(&stored)).map_err(io("global heap"))?;
    }
    let mut links = Vec::with_capacity(datasets.len());
    for (d, h) in datasets.iter().zip(headers) {
        links.push((d.name, c.pos));
        c.write_all(&h.finish()?).map_err(io("object header"))?;
    }
    let mut root = Header::group(&links, !attrs.is_empty())?;
    let vtype = vlen_utf8_message();
    let mut index = 0u32;
    for (name, v) in attrs {
        // An empty string is stored as length 0 with no heap object, as libhdf5 does.
        let at = match v.is_empty() {
            true => (0, 0, 0),
            false => {
                index += 1;
                (v.len() as u32, heap_at, index)
            }
        };
        root.str_attribute(name, &vtype, at)?;
    }
    let root_at = c.pos;
    c.write_all(&root.finish()?).map_err(io("root group"))?;
    let eof = c.pos;
    let mut out = c.out;
    out.seek(SeekFrom::Start(0)).map_err(io("superblock"))?;
    out.write_all(&superblock(eof, root_at))
        .map_err(io("superblock"))?;
    out.flush().map_err(io("file"))
}

#[cfg(test)]
#[path = "hdf5_writer_tests.rs"]
mod tests;
