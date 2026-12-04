//! How many header-table bytes an ISMRMRD dataset may allocate, judged by what the file stores.
//! HDF5 reads a chunk that was never written as the fill value, so a declared extent says nothing
//! about the file: every chunk covering the declared rows must be stored, and every index entry
//! must lie inside the file, because the sizes it declares are the file's own claims. A filtered
//! table may then be `DEFLATE_MAX_RATIO` times the stored bytes of those chunks, DEFLATE's largest
//! expansion. An unfiltered table cannot be larger than the file.

use super::error::{Error, Result};
use super::hdf5::Open;
use super::hdf5_index;
use hdf5_reader::messages::layout::DataLayout;
use std::collections::BTreeMap;

/// DEFLATE's largest expansion ratio, the bound on a filtered table's decoded size.
pub const DEFLATE_MAX_RATIO: u64 = 1032;

fn corrupt(path: &str, why: String) -> Error {
    Error::Io(format!("{path}: corrupt ISMRMRD file: {why}"))
}

/// The table bytes `rows x rec` the dataset may allocate. Raises before any allocation when the
/// file does not store the rows; `layout` is the dataset's layout message.
pub fn table_bytes(
    open: &Open,
    layout: Option<DataLayout>,
    filtered: bool,
    (rows, rec): (u64, u64),
    file_len: u64,
    path: &str,
) -> Result<u64> {
    let need = rows
        .checked_mul(rec)
        .ok_or_else(|| corrupt(path, format!("{rows} acquisitions of {rec} bytes overflow")))?;
    let Some(DataLayout::Chunked {
        address,
        dims,
        chunk_indexing,
        ..
    }) = layout
    else {
        if need > file_len {
            return Err(corrupt(
                path,
                format!("{rows} acquisitions of {rec} bytes exceed the file ({file_len} bytes)"),
            ));
        }
        return Ok(need);
    };
    let dims: Vec<u64> = dims.iter().map(|&d| u64::from(d)).collect();
    // Layout v4 keeps the element size as a trailing chunk dimension.
    let cdims = if dims.len() == 2 && dims[1] == rec {
        &dims[..1]
    } else {
        &dims[..]
    };
    let &[cdim] = cdims else {
        return Err(corrupt(
            path,
            format!("chunk dims {dims:?} do not fit a 1-D table"),
        ));
    };
    if cdim == 0 {
        return Err(corrupt(path, "chunk dims hold a zero".into()));
    }
    let sb = open.h5().superblock();
    let undefined = address == u64::MAX >> (64 - 8 * u32::from(sb.offset_size));
    let found = if undefined {
        Vec::new()
    } else {
        hdf5_index::chunk_entries(
            open.h5(),
            address,
            &[rows],
            &[cdim as u32],
            rec as usize,
            filtered,
            chunk_indexing.as_ref(),
        )?
    };
    let mut stored = BTreeMap::new();
    for e in found {
        let end = sb
            .base_address
            .checked_add(e.address)
            .and_then(|a| a.checked_add(e.size));
        if end.is_none_or(|end| end > file_len) {
            return Err(corrupt(
                path,
                format!(
                    "a chunk of {} bytes at {} lies outside the file",
                    e.size, e.address
                ),
            ));
        }
        let off = *e
            .offsets
            .first()
            .ok_or_else(|| corrupt(path, "chunk key without an offset".into()))?;
        if off % cdim != 0 {
            return Err(corrupt(path, format!("bad chunk coordinate {off}")));
        }
        // A chunk past the extent is stale, as libhdf5 reads it.
        if off >= rows {
            continue;
        }
        if stored.insert(off, e.size).is_some() {
            return Err(corrupt(path, format!("chunk at {off} indexed twice")));
        }
    }
    let total = rows.div_ceil(cdim);
    if stored.len() as u64 != total {
        return Err(corrupt(
            path,
            format!(
                "{} of {total} chunks covering {rows} acquisitions are not stored; HDF5 reads them as fill",
                total - stored.len() as u64
            ),
        ));
    }
    // Entries may overlap in a corrupt file, so the sum is capped at the file length.
    let held = stored
        .values()
        .fold(0u64, |s, &n| s.saturating_add(n))
        .min(file_len);
    let ratio = if filtered { DEFLATE_MAX_RATIO } else { 1 };
    if need > held.saturating_mul(ratio) || (!filtered && need > file_len) {
        return Err(corrupt(
            path,
            format!("{rows} acquisitions need {need} bytes; the stored chunks hold {held} bytes"),
        ));
    }
    Ok(need)
}
