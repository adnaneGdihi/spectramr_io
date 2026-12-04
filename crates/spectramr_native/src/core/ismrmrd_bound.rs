//! How many header-table bytes an ISMRMRD dataset may allocate, judged by what the file stores.
//! HDF5 reads a chunk that was never written as the fill value, so a declared extent says nothing
//! about the file: every chunk covering the declared rows must be stored. A filtered table may
//! then be `DEFLATE_MAX_RATIO` times the stored bytes of those chunks, DEFLATE's largest
//! expansion. An unfiltered contiguous table cannot be larger than the file.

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
            chunk_indexing.as_ref(),
        )?
    };
    let mut stored = BTreeMap::new();
    for e in found {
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
    let ratio = if filtered { DEFLATE_MAX_RATIO } else { 1 };
    let held: u64 = stored.values().fold(0, |s, &n| s.saturating_add(n));
    if need > held.saturating_mul(ratio) {
        return Err(corrupt(
            path,
            format!("{rows} acquisitions need {need} bytes; the stored chunks hold {held} bytes"),
        ));
    }
    Ok(need)
}
