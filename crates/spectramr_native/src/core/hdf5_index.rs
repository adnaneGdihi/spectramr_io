//! Chunk-index walks for the HDF5 reader, through `hdf5-reader`'s public collectors. The library
//! verifies object-header, B-tree v2 and fixed-array header checksums but not fixed-array data
//! blocks, which hold the chunk addresses; those are verified here, as libhdf5 does. Extensible
//! arrays (one unlimited axis) skip their index-block checksum in the library, so they raise.

use super::hdf5::{Error, Result, fmt_err};
use hdf5_reader::checksum::jenkins_lookup3;
use hdf5_reader::chunk_index::{self, ChunkEntry};
use hdf5_reader::messages::layout::ChunkIndexing;
use hdf5_reader::{Hdf5File, btree_v1, fixed_array};

fn read(h5: &Hdf5File, at: u64, len: u64) -> Result<Vec<u8>> {
    let len = usize::try_from(len).map_err(|_| Error::Io("chunk index length overflows".into()))?;
    Ok(h5.storage().read_range(at, len).map_err(fmt_err)?.to_vec())
}

fn le(b: &[u8]) -> u64 {
    b.iter()
        .rev()
        .fold(0u64, |acc, &x| (acc << 8) | u64::from(x))
}

/// `block` is the checksummed bytes followed by the stored lookup3 checksum.
fn check(block: &[u8], what: &str) -> Result<()> {
    let Some(at) = block.len().checked_sub(4) else {
        return Err(Error::Io(format!(
            "fixed-array chunk index: {what} shorter than its checksum"
        )));
    };
    let (body, sum) = block.split_at(at);
    if jenkins_lookup3(body) != le(sum) as u32 {
        return Err(Error::Io(format!(
            "fixed-array chunk index: incorrect {what} checksum (corrupt file)"
        )));
    }
    Ok(())
}

/// Verifies the data block (and each initialized page) of the fixed array whose header is at `at`.
pub fn verify_fixed_array(h5: &Hdf5File, at: u64) -> Result<()> {
    let sb = h5.superblock();
    let (o, l) = (u64::from(sb.offset_size), u64::from(sb.length_size));
    let hdr = read(h5, at, 8 + l + o)?;
    if &hdr[..4] != b"FAHD" {
        return Err(Error::Io("fixed-array header signature mismatch".into()));
    }
    let (entry, bits) = (u64::from(hdr[6]), u32::from(hdr[7]));
    let n = le(&hdr[8..(8 + l) as usize]);
    let dblk = le(&hdr[(8 + l) as usize..(8 + l + o) as usize]);
    if dblk == u64::MAX >> (64 - 8 * o) || n == 0 {
        return Ok(());
    }
    let prefix = 6 + o;
    let run = |count: u64| {
        count
            .checked_mul(entry)
            .and_then(|b| b.checked_add(4))
            .ok_or_else(|| Error::Io("fixed-array size overflows".into()))
    };
    let sum = |a: u64, b: u64| {
        a.checked_add(b)
            .ok_or_else(|| Error::Io("fixed-array size overflows".into()))
    };
    let per_page = 1u64.checked_shl(bits).filter(|&p| bits > 0 && n > p);
    let Some(pp) = per_page else {
        return check(&read(h5, dblk, sum(prefix, run(n)?)?)?, "data block");
    };
    let pages = n.div_ceil(pp);
    let head = read(h5, dblk, sum(prefix, sum(pages.div_ceil(8), 4)?)?)?;
    check(&head, "data block prefix")?;
    let bitmap = &head[prefix as usize..head.len() - 4];
    let mut pos = dblk + head.len() as u64;
    for p in 0..pages {
        let count = if p + 1 == pages && !n.is_multiple_of(pp) {
            n % pp
        } else {
            pp
        };
        let len = run(count)?;
        if bitmap[(p / 8) as usize] & (0x80 >> (p % 8)) != 0 {
            check(&read(h5, pos, len)?, "data block page")?;
        }
        pos = pos
            .checked_add(len)
            .ok_or_else(|| Error::Io("fixed-array page offset overflows".into()))?;
    }
    Ok(())
}

/// Bytes of one unfiltered chunk with dims `cdims` and element size `es`.
fn unfiltered_chunk_bytes(cdims: &[u32], es: usize) -> Result<u64> {
    let es = u64::try_from(es).map_err(|_| Error::Io("element size overflows".into()))?;
    cdims
        .iter()
        .try_fold(es, |acc, &c| acc.checked_mul(u64::from(c)))
        .ok_or_else(|| Error::Io("single chunk size overflows".into()))
}

/// The chunk index entries of a dataset whose layout starts at `at`. `filtered` says whether the
/// dataset has a filter pipeline; an unfiltered single chunk stores no size, so it is its extent.
pub fn chunk_entries(
    h5: &Hdf5File,
    at: u64,
    shape: &[u64],
    cdims: &[u32],
    es: usize,
    filtered: bool,
    idx: Option<&ChunkIndexing>,
) -> Result<Vec<ChunkEntry>> {
    let st = h5.storage();
    let (o, l) = (h5.superblock().offset_size, h5.superblock().length_size);
    let ndim = shape.len();
    let r = match idx {
        None => {
            let leaves = btree_v1::collect_btree_v1_leaves_storage(
                st,
                at,
                o,
                l,
                Some(ndim as u32),
                cdims,
                None,
            )
            .map_err(fmt_err)?;
            return leaves
                .into_iter()
                .map(|(k, address)| match k {
                    btree_v1::BTreeV1Key::RawData {
                        chunk_size,
                        filter_mask,
                        offsets,
                    } if offsets.len() >= ndim => Ok(ChunkEntry {
                        address,
                        size: u64::from(chunk_size),
                        filter_mask,
                        offsets,
                    }),
                    _ => Err(Error::Io("chunk B-tree holds a non-chunk key".into())),
                })
                .collect();
        }
        Some(ChunkIndexing::SingleChunk {
            filtered_size,
            filters,
        }) => {
            let size = if filtered {
                *filtered_size
            } else {
                unfiltered_chunk_bytes(cdims, es)?
            };
            return Ok(vec![chunk_index::single_chunk_entry(
                at, size, *filters, ndim,
            )]);
        }
        Some(ChunkIndexing::BTreeV2) => {
            chunk_index::collect_v2_chunk_entries_storage(st, at, o, l, ndim as u32, cdims, None)
        }
        Some(ChunkIndexing::Implicit) => {
            chunk_index::collect_implicit_chunk_entries(at, shape, cdims, es, None, st.len())
        }
        Some(ChunkIndexing::FixedArray { .. }) => {
            verify_fixed_array(h5, at)?;
            fixed_array::collect_fixed_array_chunk_entries_storage(st, at, o, l, shape, cdims, None)
        }
        Some(ChunkIndexing::ExtensibleArray { .. }) => {
            return Err(Error::Unsupported(
                "extensible-array chunk index (a dataset with one unlimited axis): its checksums are not verified".into(),
            ));
        }
    };
    r.map_err(fmt_err)
}
