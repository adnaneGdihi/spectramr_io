//! The HDF5 subset the owners write with h5py, hand-written on the reader's own definitions
//! (`hdf5_types`, `hdf5_filters`, `hdf5_reader`'s checksum and filter ids): datasets at h5py
//! paths (intermediate groups created, `hdf5_writer_groups`), in either byte order, contiguous
//! (`create_dataset(key, data=a)`) or chunked with shuffle and deflate (h5py's guessed chunks
//! unless given), resizable (`max_shape`), and root, group and dataset attributes: strings and
//! numeric, fixed-string or compound scalars and arrays. A dataset may also be a compound, a
//! fixed-length string or hold variable-length values ([`Extra`]). The global heap is written
//! first (so every reference is known), then data streamed from the strided view, then metadata,
//! and the superblock last, after an optional user block.
//!
//! Peak memory: one stream chunk (`publish::BUF`) for contiguous data, `threads` chunks for
//! chunked data, a copy of each variable-length dataset's records, and the metadata.

use super::dtype::DType;
use super::error::{Error, Result};
use super::hdf5_heap::{EMPTY, Heap, Ref, encode};
use super::hdf5_ty::{Slot, Ty};
use super::hdf5_types::vlen_string_message;
use super::hdf5_writer_attrs::{put_attrs, texts};
use super::hdf5_writer_chunks::{write_btree, write_chunks};
use super::hdf5_writer_meta::{
    Header, SUPERBLOCK_LEN, UNDEF, chunked_layout, contiguous_layout, pipeline, superblock,
};
use super::publish::{BUF, Counted, write_err};
use super::strided::View;
use std::collections::HashMap;
use std::io::{Seek, SeekFrom, Write};

pub use super::hdf5_writer_attrs::Attr;
pub use super::hdf5_writer_check::{MAX_RANK, Plan, plan, text_len};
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

fn write_data<W: Write>(
    c: &mut Counted<W>,
    d: &Dataset,
    (dtype, dims, max): (&[u8], &Option<Vec<u32>>, Option<&[u64]>),
    threads: usize,
) -> Result<Header> {
    let view = d.view;
    let (layout, pipe) = match (&d.storage, dims) {
        (Storage::Contiguous, None) => {
            let size = (view.len() * view.item()) as u64;
            let addr = if size == 0 { UNDEF } else { c.n };
            view.stream(c, BUF, |_| {})
                .map_err(write_err("dataset data"))?;
            (contiguous_layout(addr, size), Vec::new())
        }
        (Storage::Chunked { filters, .. }, Some(dims)) => {
            let usize_dims: Vec<usize> = dims.iter().map(|&x| x as usize).collect();
            let mut pos = c.n;
            let entries = write_chunks(c, &mut pos, view, &usize_dims, *filters, threads)?;
            let root = write_btree(c, &mut pos, &entries, &usize_dims)?;
            let item = view.item() as u32;
            let shuffle = filters.shuffle.then_some(item);
            (
                chunked_layout(root, dims, item),
                pipeline(shuffle, filters.deflate),
            )
        }
        _ => {
            return Err(Error::Value(format!(
                "dataset {:?}: its storage does not match its plan",
                d.name
            )));
        }
    };
    Header::dataset((view.shape(), max), dtype, &layout, &pipe)
}

/// Write `datasets` (h5py paths: intermediate groups created) and the root `attrs` as one file.
pub fn write<W: Write + Seek>(
    out: W,
    datasets: &[Dataset],
    attrs: &[(&str, Attr)],
    threads: usize,
) -> Result<()> {
    let contents = Contents {
        datasets,
        attrs,
        ..Contents::default()
    };
    write_plan(out, &plan(&contents)?, threads)
}

/// A scalar variable-length string dataset (`f[name] = "..."`): its bytes and whether `str` (UTF-8).
pub struct Text<'a> {
    pub name: &'a str,
    pub value: &'a [u8],
    pub utf8: bool,
}

/// What a dataset of [`Contents::datasets`] has beyond a numeric type.
pub struct Extra<'a> {
    pub name: &'a str,
    /// The element type, replacing the dataset's `dtype` and `big`; `view.item()` is its size.
    pub ty: Option<Ty>,
    /// The variable-length values of a `ty` that has any, one per slot of each element in C
    /// order (see [`Ty::slots`]); the data holds their heap references. Written contiguous.
    pub vlen: &'a [Vec<u8>],
    /// The largest extent of each axis, `None` for an unlimited one (h5py's `maxshape`).
    pub max_shape: Option<&'a [Option<usize>]>,
}

/// File-level options of h5py's `File(...)`.
#[derive(Clone, Copy, Default)]
pub struct FileOptions {
    /// The user block's length: zeros before the HDF5 data (a power of two, at least 512).
    pub userblock: u64,
    /// Superblock version 3 (`libver` of v1.10 and later), which SWMR readers require.
    pub v3: bool,
}

/// Everything one file holds: arrays, scalar string datasets, groups, and the attributes of the
/// root and of the objects below it.
#[derive(Default)]
pub struct Contents<'a> {
    pub datasets: &'a [Dataset<'a>],
    pub strings: &'a [Text<'a>],
    pub attrs: &'a [(&'a str, Attr<'a>)],
    /// Attributes of the dataset, string dataset or group (explicit or implied) of that name.
    pub object_attrs: &'a [(&'a str, Vec<(&'a str, Attr<'a>)>)],
    /// Groups created explicitly, so an empty one exists.
    pub groups: &'a [&'a str],
    pub extras: &'a [Extra<'a>],
    pub options: FileOptions,
}

/// Write the user block's zeros.
fn userblock<W: Write>(out: &mut W, n: u64) -> Result<()> {
    let zeros = [0u8; 4096];
    let mut left = n;
    while left > 0 {
        let k = left.min(zeros.len() as u64) as usize;
        out.write_all(&zeros[..k])
            .map_err(write_err("user block"))?;
        left -= k as u64;
    }
    Ok(())
}

/// One dataset's records with each variable-length slot holding its heap reference.
fn vlen_records(d: &Dataset, e: &Extra, slots: &[Slot], refs: &[Ref], at: &mut usize) -> Vec<u8> {
    let (n, item) = (d.view.len(), d.view.item());
    let mut bytes = vec![0u8; n * item];
    d.view.gather(0, &mut bytes);
    for (i, payload) in e.vlen.iter().enumerate() {
        let (el, s) = (i / slots.len(), slots[i % slots.len()]);
        let r: Ref = match payload.is_empty() {
            true => EMPTY,
            false => {
                *at += 1;
                (payload.len() as u32, refs[*at - 1].1, refs[*at - 1].2)
            }
        };
        // The length held is a count of items, not of bytes.
        let r = (r.0 / s.item as u32, r.1, r.2);
        bytes[el * item + s.at..][..16].copy_from_slice(&encode(r));
    }
    bytes
}

/// Write a checked [`Plan`] of a whole [`Contents`]. Heap order: root attributes, each object's
/// attributes (in `object_attrs` order), the variable-length datasets' values, then the string
/// datasets' values.
pub fn write_plan<W: Write + Seek>(mut out: W, p: &Plan, threads: usize) -> Result<()> {
    let (f, names) = (p.contents, &p.names);
    let ub = f.options.userblock;
    userblock(&mut out, ub)?;
    let mut c = Counted::new(out);
    c.write_all(&[0u8; SUPERBLOCK_LEN])
        .map_err(write_err("superblock"))?;
    let mut heap = Heap::default();
    texts(f.attrs).for_each(|t| heap.push(t));
    for (_, list) in f.object_attrs {
        texts(list).for_each(|t| heap.push(t));
    }
    let vlen_at = heap.count();
    for e in p.extras.iter().flatten() {
        e.vlen
            .iter()
            .filter(|v| !v.is_empty())
            .for_each(|v| heap.push(v));
    }
    let string_at = heap.count();
    f.strings
        .iter()
        .map(|t| t.value)
        .filter(|v| !v.is_empty())
        .for_each(|v| heap.push(v));
    let heap_at = c.n;
    heap.write(&mut c).map_err(write_err("global heap"))?;
    let refs = heap.references(heap_at);
    let mut headers = Vec::with_capacity(names.len());
    let mut cursor = vlen_at;
    for (i, ((d, t), k)) in f.datasets.iter().zip(&p.types).zip(&p.chunks).enumerate() {
        let max = p.max[i].as_deref();
        let h = match (&p.extras[i], &p.slots[i]) {
            (Some(e), s) if !s.is_empty() => {
                let bytes = vlen_records(d, e, s, &refs, &mut cursor);
                let layout = contiguous_layout(c.n, bytes.len() as u64);
                c.write_all(&bytes).map_err(write_err("dataset data"))?;
                Header::dataset((d.view.shape(), max), t, &layout, &[])?
            }
            _ => write_data(&mut c, d, (t, k, max), threads)?,
        };
        headers.push(h);
    }
    let mut index = string_at;
    for t in f.strings {
        let at = match t.value.is_empty() {
            true => EMPTY,
            false => {
                index += 1;
                refs[index - 1]
            }
        };
        let addr = c.n;
        c.write_all(&encode(at))
            .map_err(write_err("string dataset"))?;
        let vtype = vlen_string_message(t.utf8);
        headers.push(Header::dataset(
            (&[], None),
            &vtype,
            &contiguous_layout(addr, 16),
            &[],
        )?);
    }
    let mut next = 0usize;
    let mut root = Header::default();
    put_attrs(&mut root, f.attrs, &refs, &mut next)?;
    let mut groups: HashMap<String, Header> = HashMap::new();
    let index: HashMap<&str, usize> = names.iter().enumerate().map(|(k, n)| (*n, k)).collect();
    for (owner, list) in f.object_attrs {
        let mut h = Header::default();
        if index.contains_key(owner) {
            h.attribute_info()?; // `Header::group` writes a group's
        }
        put_attrs(&mut h, list, &refs, &mut next)?;
        match index.get(owner).copied() {
            Some(k) => headers[k].append(h),
            None => {
                groups.insert(super::hdf5_writer_groups::normal(owner), h);
            }
        }
    }
    let mut addrs = Vec::with_capacity(headers.len());
    for h in headers {
        addrs.push(c.n);
        c.write_all(&h.finish()?)
            .map_err(write_err("object header"))?;
    }
    let links = p
        .tree
        .write(&mut c, &addrs, &mut |path| Ok(groups.remove(path)))?;
    let mut group = Header::group(&links, !f.attrs.is_empty())?;
    group.append(root);
    let root_at = c.n;
    c.write_all(&group.finish()?)
        .map_err(write_err("root group"))?;
    let eof = ub + c.n;
    let mut out = c.inner;
    out.seek(SeekFrom::Start(ub))
        .map_err(write_err("superblock"))?;
    out.write_all(&superblock(eof, root_at, ub, f.options.v3))
        .map_err(write_err("superblock"))?;
    out.flush().map_err(write_err("file"))
}

#[cfg(test)]
#[path = "hdf5_writer_tests.rs"]
mod tests;
