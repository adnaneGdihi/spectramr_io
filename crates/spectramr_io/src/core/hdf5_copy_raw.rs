//! The raw half of the HDF5 copy (`hdf5_copy`): storage and maximum shape of a dataset, and the
//! datasets that are not numeric arrays (compound and fixed-length string values, scalar string
//! datasets). Host-only file I/O.

use super::error::Result;
use super::hdf5::{self, Open};
use super::hdf5_copy::{Value, unsupported};
use super::hdf5_list;
use super::hdf5_ty::{Ty, from_lib};
use super::hdf5_writer::{Filters, Storage};
use hdf5_reader::dataset::Dataset;
use hdf5_reader::{Datatype, StringEncoding, VarLenKind};

pub(super) const DEFLATE: u16 = 1;
pub(super) const SHUFFLE: u16 = 2;

/// The writer's storage for chunks `dims` of a dataset of `shape` under `filters`; a chunk axis
/// longer than the dataset is clamped, and a zero-length one means contiguous.
pub(super) fn storage_from(
    dims: impl Iterator<Item = u64>,
    shape: &[u64],
    filters: &[(u16, Vec<u32>)],
) -> Storage {
    let chunks: Vec<usize> = dims.zip(shape).map(|(c, &n)| c.min(n) as usize).collect();
    if chunks.contains(&0) {
        return Storage::Contiguous;
    }
    let deflate = filters
        .iter()
        .find(|f| f.0 == DEFLATE)
        .map(|f| f.1.first().copied().unwrap_or(4));
    Storage::Chunked {
        chunks: Some(chunks),
        filters: Filters {
            shuffle: filters.iter().any(|f| f.0 == SHUFFLE),
            deflate,
        },
    }
}

/// The storage a dataset's header gives, for the types that have no `Plan`; any filter but
/// shuffle and deflate raises.
fn storage_raw(open: &Open, full: &str, ds: &Dataset, item: usize) -> Result<Storage> {
    let header = open
        .h5()
        .get_or_parse_header(ds.address())
        .map_err(hdf5::fmt_err)?;
    let (_, filters, _) = hdf5::storage(full, &header.messages, item)?;
    if let Some((id, _)) = filters.iter().find(|f| f.0 != DEFLATE && f.0 != SHUFFLE) {
        return Err(unsupported(full, &format!("filter {id}")));
    }
    let Some(dims) = ds.chunks().filter(|d| d.len() == ds.shape().len()) else {
        return Ok(Storage::Contiguous);
    };
    Ok(storage_from(
        dims.into_iter().map(u64::from),
        ds.shape(),
        &filters,
    ))
}

/// `maxshape` of `ds` when it can grow or is not its current shape.
pub(super) fn max_of(ds: &Dataset) -> Option<Vec<Option<usize>>> {
    let max = ds.max_dims()?;
    let grows = max.iter().zip(ds.shape()).any(|(m, n)| m != n);
    grows.then(|| {
        max.iter()
            .map(|&m| (m != u64::MAX).then_some(m as usize))
            .collect()
    })
}

/// A dataset of a compound or fixed-length string type, as raw records.
pub(super) fn raw_value(open: &Open, full: &str, ds: &Dataset) -> Result<Value> {
    let ty = from_lib(ds.dtype())
        .ok_or_else(|| unsupported(full, &format!("element type {:?}", ds.dtype())))?;
    if ty.has_vlen() {
        return Err(unsupported(full, "a dataset with variable-length members"));
    }
    Ok(Value::Raw {
        storage: storage_raw(open, full, ds, ty.size())?,
        shape: ds.shape().iter().map(|&n| n as usize).collect(),
        bytes: ds.read_raw_bytes().map_err(hdf5::fmt_err)?,
        ty,
    })
}

pub(super) fn string_value(open: &Open, full: &str, ds: &Dataset) -> Result<Value> {
    let dt = ds.dtype();
    let utf8 = match dt {
        Datatype::String { encoding, .. }
        | Datatype::VarLen {
            kind: VarLenKind::String,
            encoding,
            ..
        } => matches!(encoding, StringEncoding::Utf8),
        _ => return Err(unsupported(full, &format!("element type {dt:?}"))),
    };
    if !ds.shape().is_empty() {
        return Err(unsupported(
            full,
            &format!(
                "string dataset of shape {:?}; only scalars are copied",
                ds.shape()
            ),
        ));
    }
    let (bytes, fixed) = hdf5_list::string_bytes(open, full)?;
    match (fixed, from_lib(dt)) {
        (false, _) => Ok(Value::Text(bytes, utf8)),
        (true, Some(Ty::Fixed(n))) => {
            let raw = ds.read_raw_bytes().map_err(hdf5::fmt_err)?;
            Ok(Value::Raw {
                ty: Ty::Fixed(n),
                shape: Vec::new(),
                bytes: raw.get(..n).unwrap_or(&raw).to_vec(),
                storage: Storage::Contiguous,
            })
        }
        (true, _) => Err(unsupported(
            full,
            "a UTF-8 or space-padded fixed-length string dataset",
        )),
    }
}
