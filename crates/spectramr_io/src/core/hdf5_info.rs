//! What an HDF5 object is made of, from its metadata alone: a dataset's shape, maximum shape,
//! element type (a numpy spelling, a compound as numpy's dict form, a variable-length value as
//! `("vlen", inner)`), storage layout, chunk shape and chunk index, filter pipeline as h5py names
//! it, and the links of a group (`hdf5_links`). No data byte is read; callers open with
//! `hdf5::open_probe`. File I/O is host-only.
//!
//! Peak memory: the object's header.

use super::hdf5::{Error, Open, Result, fmt_err, not_found};
use super::hdf5_links::{Target, links};
use super::hdf5_list::{dataset_of, group_at, trimmed};
use super::hdf5_ty::{Ty, from_lib};
use super::hdf5_types::{elem_of, numpy_spelling};
use super::reader::Attr;
use hdf5_reader::messages::HdfMessage;
use hdf5_reader::messages::layout::{ChunkIndexing, DataLayout};
use hdf5_reader::{Datatype, StringEncoding, StringSize, VarLenKind};

fn dict(items: Vec<(&str, Attr)>) -> Attr {
    Attr::Dict(items.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn ints(v: impl IntoIterator<Item = u64>) -> Attr {
    Attr::Tuple(v.into_iter().map(|n| Attr::Int(n as i64)).collect())
}

/// The element type of `dt` as numpy would name it.
fn spec(dt: &Datatype) -> Attr {
    let vlen = |inner: Attr| Attr::Tuple(vec![Attr::Str("vlen".into()), inner]);
    let text = |utf8: bool| Attr::Str(if utf8 { "str" } else { "bytes" }.into());
    match dt {
        Datatype::String {
            size: StringSize::Variable,
            encoding,
            ..
        }
        | Datatype::VarLen {
            kind: VarLenKind::String,
            encoding,
            ..
        } => vlen(text(matches!(encoding, StringEncoding::Utf8))),
        Datatype::VarLen { base, .. } => vlen(spec(base)),
        Datatype::Array { base, dims } => Attr::Tuple(vec![spec(base), ints(dims.iter().copied())]),
        Datatype::Compound { size, fields } if elem_of(dt).is_err() => dict(vec![
            (
                "names",
                Attr::List(fields.iter().map(|f| Attr::Str(f.name.clone())).collect()),
            ),
            (
                "formats",
                Attr::List(fields.iter().map(|f| spec(&f.datatype)).collect()),
            ),
            (
                "offsets",
                Attr::List(
                    fields
                        .iter()
                        .map(|f| Attr::Int(i64::from(f.byte_offset)))
                        .collect(),
                ),
            ),
            ("itemsize", Attr::Int(i64::from(*size))),
        ]),
        other => numpy_spelling(other).map_or_else(|| Attr::Str(format!("{other:?}")), Attr::Str),
    }
}

/// h5py's name for filter `id`.
fn filter_name(id: u16) -> &'static str {
    match id {
        1 => "gzip",
        2 => "shuffle",
        3 => "fletcher32",
        4 => "szip",
        5 => "nbit",
        6 => "scaleoffset",
        32000 => "lzf",
        32004 => "lz4",
        _ => "unknown",
    }
}

fn index_name(i: Option<&ChunkIndexing>) -> &'static str {
    match i {
        None => "btree_v1",
        Some(ChunkIndexing::SingleChunk { .. }) => "single_chunk",
        Some(ChunkIndexing::Implicit) => "implicit",
        Some(ChunkIndexing::FixedArray { .. }) => "fixed_array",
        Some(ChunkIndexing::ExtensibleArray { .. }) => "extensible_array",
        Some(ChunkIndexing::BTreeV2) => "btree_v2",
    }
}

/// The description of the group or dataset at `path`; `Key` when there is none.
pub fn info(open: &Open, path: &str) -> Result<Attr> {
    let p = trimmed(path);
    match group_at(open, &p) {
        Ok(_) => return Ok(dict(vec![("kind", Attr::Str("group".into()))])),
        Err(Error::Key(_)) => {}
        Err(e) => return Err(e),
    }
    let ds = open.h5().dataset(&p).map_err(|e| match not_found(&e) {
        true => Error::Key(format!("no object '{path}'")),
        false => fmt_err(e),
    })?;
    let header = open
        .h5()
        .get_or_parse_header(ds.address())
        .map_err(fmt_err)?;
    let (mut layout, mut index, mut filters) = ("contiguous", None, Vec::new());
    let mut chunks = Attr::None;
    for m in &header.messages {
        match m {
            HdfMessage::DataLayout(l) => match &l.layout {
                DataLayout::Compact { .. } => layout = "compact",
                DataLayout::Contiguous { .. } => {}
                DataLayout::Chunked { chunk_indexing, .. } => {
                    layout = "chunked";
                    index = Some(index_name(chunk_indexing.as_ref()));
                    chunks = ds
                        .chunks()
                        .map_or(Attr::None, |c| ints(c.into_iter().map(u64::from)));
                }
            },
            HdfMessage::FilterPipeline(f) => filters = f.filters.clone(),
            _ => {}
        }
    }
    let by_name = |name: &str| filters.iter().find(|f| filter_name(f.id) == name);
    let compression = ["gzip", "lzf", "szip"]
        .into_iter()
        .find_map(|n| by_name(n).map(|f| (n, f)));
    let opts = |id: u16, cd: &[u32]| match id {
        1 => cd.first().map_or(Attr::None, |&l| Attr::Int(i64::from(l))),
        _ => ints(cd.iter().map(|&c| u64::from(c))),
    };
    let max = ds.max_dims().map(|m| {
        Attr::Tuple(
            m.iter()
                .map(|&x| {
                    if x == u64::MAX {
                        Attr::None
                    } else {
                        Attr::Int(x as i64)
                    }
                })
                .collect(),
        )
    });
    Ok(dict(vec![
        ("kind", Attr::Str("dataset".into())),
        ("shape", ints(ds.shape().iter().copied())),
        (
            "maxshape",
            max.unwrap_or_else(|| ints(ds.shape().iter().copied())),
        ),
        ("dtype", spec(ds.dtype())),
        ("layout", Attr::Str(layout.into())),
        ("chunks", chunks),
        (
            "chunk_index",
            index.map_or(Attr::None, |i| Attr::Str(i.into())),
        ),
        (
            "filters",
            Attr::List(
                filters
                    .iter()
                    .map(|f| {
                        dict(vec![
                            ("id", Attr::Int(i64::from(f.id))),
                            ("name", Attr::Str(filter_name(f.id).into())),
                            (
                                "client_data",
                                ints(f.client_data.iter().map(|&c| u64::from(c))),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "compression",
            compression.map_or(Attr::None, |(n, _)| Attr::Str(n.into())),
        ),
        (
            "compression_opts",
            compression.map_or(Attr::None, |(_, f)| opts(f.id, &f.client_data)),
        ),
        ("shuffle", Attr::Bool(by_name("shuffle").is_some())),
        ("fletcher32", Attr::Bool(by_name("fletcher32").is_some())),
    ]))
}

/// `[{name, kind, target, file, address}]` of the links of `group`: `kind` is `hard`, `soft` or
/// `external`; `address` is a hard link's object (equal for two names of one object).
pub fn link_list(open: &Open, group: &str) -> Result<Attr> {
    Ok(Attr::List(
        links(open, group)?
            .into_iter()
            .map(|l| {
                let (kind, target, file, address) = match l.target {
                    Target::Hard(a) => ("hard", Attr::None, Attr::None, Attr::Int(a as i64)),
                    Target::Soft(p) => ("soft", Attr::Str(p), Attr::None, Attr::None),
                    Target::External { file, path } => {
                        ("external", Attr::Str(path), Attr::Str(file), Attr::None)
                    }
                };
                dict(vec![
                    ("name", Attr::Str(l.name)),
                    ("kind", Attr::Str(kind.into())),
                    ("target", target),
                    ("file", file),
                    ("address", address),
                ])
            })
            .collect(),
    ))
}

/// `(spec, shape, bytes)` of a compound or array dataset of a fixed-size type: its records in file order, `shape` elements of the spec's `itemsize`.
pub fn records(open: &Open, key: &str) -> Result<Attr> {
    let ds = dataset_of(open, key)?;
    // Fixed-length string datasets are read by `hdf5_strings::string_array`.
    if from_lib(ds.dtype()).is_none_or(|t| t.has_vlen() || matches!(t, Ty::Fixed(_))) {
        return Err(Error::Unsupported(format!(
            "'{key}' ({:?}) is not a compound or array dataset of a fixed-size type",
            ds.dtype()
        )));
    }
    let bytes = ds.read_raw_bytes().map_err(fmt_err)?;
    Ok(Attr::Tuple(vec![
        spec(ds.dtype()),
        ints(ds.shape().iter().copied()),
        Attr::Bytes(bytes),
    ]))
}

/// `(item spec, shape, [bytes])` of a dataset of variable-length sequences: each element's items
/// as bytes in the item type's byte order.
pub fn vlen_values(open: &Open, key: &str) -> Result<Attr> {
    let ds = dataset_of(open, key)?;
    let Datatype::VarLen {
        base,
        kind: VarLenKind::Sequence,
        ..
    } = ds.dtype()
    else {
        return Err(Error::Unsupported(format!(
            "'{key}' ({:?}) is not a dataset of variable-length sequences",
            ds.dtype()
        )));
    };
    let item = from_lib(base)
        .filter(|t| !t.has_vlen())
        .ok_or_else(|| Error::Unsupported(format!("'{key}': sequence items {base:?}")))?
        .size();
    let count: usize = ds.shape().iter().map(|&n| n as usize).product();
    let raw = if count == 0 {
        Vec::new()
    } else {
        ds.read_raw_bytes().map_err(fmt_err)?
    };
    let step = ds.vlen_reference_size();
    let mut values = Vec::with_capacity(count);
    for r in raw.chunks_exact(step).take(count) {
        values.push(Attr::Bytes(
            ds.resolve_vlen_reference_bytes(r, item).map_err(fmt_err)?,
        ));
    }
    Ok(Attr::Tuple(vec![
        spec(base),
        ints(ds.shape().iter().copied()),
        Attr::List(values),
    ]))
}
