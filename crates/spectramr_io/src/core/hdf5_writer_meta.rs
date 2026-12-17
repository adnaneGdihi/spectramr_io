//! The metadata structures the HDF5 writer emits, in the forms libhdf5 1.8+ and the native reader
//! both read: superblock v2, object headers v2 (lookup3 checksums), compact links, dataspace v2,
//! fill value v3, layout v3 and filter pipeline v2 messages, version-3 attribute messages and
//! one global heap collection for the variable-length string attributes.

use super::error::{Error, Result};
use hdf5_reader::checksum::jenkins_lookup3;

/// HDF5's undefined address.
pub const UNDEF: u64 = u64::MAX;
pub const SUPERBLOCK_LEN: usize = 48;
/// libhdf5 reads at least this much of a global heap collection.
const HEAP_MIN: usize = 4096;

const DATASPACE: u8 = 1;
const LINK_INFO: u8 = 2;
const DATATYPE: u8 = 3;
const FILL_VALUE: u8 = 5;
const LINK: u8 = 6;
const LAYOUT: u8 = 8;
const GROUP_INFO: u8 = 10;
const PIPELINE: u8 = 11;
const ATTRIBUTE: u8 = 12;
const ATTRIBUTE_INFO: u8 = 21;

fn u16_len(n: usize, what: &str) -> Result<u16> {
    u16::try_from(n).map_err(|_| Error::Value(format!("{what}: {n} bytes exceeds 65535")))
}

/// Superblock version 2 (3 when `v3`, which SWMR readers require; flags clear, as a closed file
/// has them): base address `base` (the user block's length), no extension, `eof` absolute and the
/// root group at `root`, relative to the base.
pub fn superblock(eof: u64, root: u64, base: u64, v3: bool) -> [u8; SUPERBLOCK_LEN] {
    let mut s = [0u8; SUPERBLOCK_LEN];
    s[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    s[8..12].copy_from_slice(&[2 + u8::from(v3), 8, 8, 0]);
    for (i, v) in [base, UNDEF, eof, root].into_iter().enumerate() {
        s[12 + 8 * i..20 + 8 * i].copy_from_slice(&v.to_le_bytes());
    }
    let sum = jenkins_lookup3(&s[..44]);
    s[44..].copy_from_slice(&sum.to_le_bytes());
    s
}

/// An object header (version 2) under construction: a run of messages, then the checksum.
#[derive(Default)]
pub struct Header {
    body: Vec<u8>,
}

impl Header {
    fn msg(&mut self, kind: u8, flags: u8, data: &[u8]) -> Result<()> {
        self.body.push(kind);
        self.body
            .extend(u16_len(data.len(), "object header message")?.to_le_bytes());
        self.body.push(flags);
        self.body.extend(data);
        Ok(())
    }

    /// A dataset: its dataspace, element type, fill value, layout and filter pipeline.
    pub fn dataset(
        (shape, max): (&[usize], Option<&[u64]>),
        dtype: &[u8],
        layout: &[u8],
        pipe: &[u8],
    ) -> Result<Self> {
        let mut h = Header::default();
        h.msg(DATASPACE, 0, &dataspace(shape, max))?;
        h.msg(DATATYPE, 1, dtype)?;
        h.msg(FILL_VALUE, 1, &fill_value(layout[1] == 2))?;
        h.msg(LAYOUT, 0, layout)?;
        if !pipe.is_empty() {
            h.msg(PIPELINE, 0, pipe)?;
        }
        Ok(h)
    }

    /// A group stored compactly: link info, group info, then one hard link per member. With
    /// `attrs`, an attribute info message too: libhdf5 counts a v2 header's attributes from it
    /// and reports none without it, even with attribute messages present.
    pub fn group(links: &[(&str, u64)], attrs: bool) -> Result<Self> {
        let mut h = Header::default();
        let mut info = vec![0u8, 0];
        info.extend(UNDEF.to_le_bytes());
        info.extend(UNDEF.to_le_bytes());
        h.msg(LINK_INFO, 0, &info)?;
        h.msg(GROUP_INFO, 0, &[0, 0])?;
        if attrs {
            h.msg(ATTRIBUTE_INFO, 0, &info)?;
        }
        for (name, addr) in links {
            h.msg(LINK, 0, &link(name, *addr)?)?;
        }
        Ok(h)
    }

    /// The messages of `other` after this header's.
    pub fn append(&mut self, other: Header) {
        self.body.extend(other.body);
    }

    /// The attribute info message an object needs before libhdf5 counts its attributes.
    pub fn attribute_info(&mut self) -> Result<()> {
        let mut info = vec![0u8, 0];
        info.extend(UNDEF.to_le_bytes());
        info.extend(UNDEF.to_le_bytes());
        self.msg(ATTRIBUTE_INFO, 0, &info)
    }

    /// A scalar attribute `name` of h5py's `str` type: `(len, heap, index)` of its value.
    pub fn str_attribute(&mut self, name: &str, vtype: &[u8], at: (u32, u64, u32)) -> Result<()> {
        let mut v = at.0.to_le_bytes().to_vec();
        v.extend(at.1.to_le_bytes());
        v.extend(at.2.to_le_bytes());
        self.attribute(name, vtype, &[], &v)
    }

    /// An attribute message (version 3, UTF-8 name): `dtype`, a scalar (empty `shape`) or simple
    /// dataspace, and `data` inline.
    pub fn attribute(
        &mut self,
        name: &str,
        dtype: &[u8],
        shape: &[usize],
        data: &[u8],
    ) -> Result<()> {
        let space = dataspace(shape, None);
        let mut a = vec![3u8, 0];
        a.extend(u16_len(name.len() + 1, "attribute name")?.to_le_bytes());
        a.extend(u16_len(dtype.len(), "attribute datatype")?.to_le_bytes());
        a.extend((space.len() as u16).to_le_bytes());
        a.push(1);
        a.extend(name.as_bytes());
        a.push(0);
        a.extend(dtype);
        a.extend(space);
        a.extend(data);
        self.msg(ATTRIBUTE, 0, &a)
    }

    /// The encoded header: prefix (4-byte chunk size), messages, lookup3 checksum.
    pub fn finish(self) -> Result<Vec<u8>> {
        let n = u32::try_from(self.body.len())
            .map_err(|_| Error::Value("object header exceeds 4 GiB".into()))?;
        let mut h = b"OHDR".to_vec();
        h.extend([2u8, 0x02]);
        h.extend(n.to_le_bytes());
        h.extend(self.body);
        let sum = jenkins_lookup3(&h);
        h.extend(sum.to_le_bytes());
        Ok(h)
    }
}

/// Dataspace version 2: scalar for rank 0, else simple, with the maximum extents (`UNDEF` for an
/// unlimited axis) when `max` is given and none otherwise (fixed size).
fn dataspace(shape: &[usize], max: Option<&[u64]>) -> Vec<u8> {
    let has_max = max.is_some() && !shape.is_empty();
    let flags = u8::from(has_max);
    let mut d = vec![2u8, shape.len() as u8, flags, u8::from(!shape.is_empty())];
    for &n in shape {
        d.extend((n as u64).to_le_bytes());
    }
    for &m in max.filter(|_| has_max).into_iter().flatten() {
        d.extend(m.to_le_bytes());
    }
    d
}

/// Fill value version 3, h5py's defaults: allocation late (contiguous) or incremental
/// (chunked), fill written only when set, and no user value (reads as zero).
fn fill_value(chunked: bool) -> Vec<u8> {
    let alloc = if chunked { 3 } else { 2 };
    vec![3, alloc | (2 << 2)]
}

/// Layout version 3, contiguous: `size` bytes at `addr` (`UNDEF` when empty).
pub fn contiguous_layout(addr: u64, size: u64) -> Vec<u8> {
    let mut l = vec![3u8, 1];
    l.extend(addr.to_le_bytes());
    l.extend(size.to_le_bytes());
    l
}

/// Layout version 3, chunked over a version-1 B-tree at `btree`; the last dimension is the
/// element size.
pub fn chunked_layout(btree: u64, chunks: &[u32], item: u32) -> Vec<u8> {
    let mut l = vec![3u8, 2, chunks.len() as u8 + 1];
    l.extend(btree.to_le_bytes());
    for &c in chunks.iter().chain([&item]) {
        l.extend(c.to_le_bytes());
    }
    l
}

/// Filter pipeline version 2, as h5py sets it: shuffle (element size) before deflate (level),
/// both optional-flagged.
pub fn pipeline(shuffle: Option<u32>, deflate: Option<u32>) -> Vec<u8> {
    use hdf5_reader::messages::filter_pipeline::{FILTER_DEFLATE, FILTER_SHUFFLE};
    let stages: Vec<(u16, u32)> = [(FILTER_SHUFFLE, shuffle), (FILTER_DEFLATE, deflate)]
        .into_iter()
        .filter_map(|(id, cd)| cd.map(|c| (id, c)))
        .collect();
    if stages.is_empty() {
        return Vec::new();
    }
    let mut p = vec![2u8, stages.len() as u8];
    for (id, cd) in stages {
        p.extend(id.to_le_bytes());
        p.extend(1u16.to_le_bytes());
        p.extend(1u16.to_le_bytes());
        p.extend(cd.to_le_bytes());
    }
    p
}

/// A hard link message (version 1) named `name` (UTF-8) to the header at `addr`.
fn link(name: &str, addr: u64) -> Result<Vec<u8>> {
    let n = name.len();
    let wide = n > 255;
    let mut l = vec![1u8, 0x10 | u8::from(wide), 1];
    match wide {
        true => l.extend(u16_len(n, "link name")?.to_le_bytes()),
        false => l.push(n as u8),
    }
    l.extend(name.as_bytes());
    l.extend(addr.to_le_bytes());
    Ok(l)
}

fn pad8(n: usize) -> usize {
    n.div_ceil(8) * 8
}

/// The size of the global heap collection holding `objects`.
pub fn heap_len(objects: &[&[u8]]) -> usize {
    let used: usize = 16 + objects.iter().map(|o| 16 + pad8(o.len())).sum::<usize>();
    (used + 16).max(HEAP_MIN)
}

/// One global heap collection holding `objects` as indices 1..=n, then its free space.
pub fn heap(objects: &[&[u8]]) -> Vec<u8> {
    let (pad, size) = (pad8, heap_len(objects));
    let mut h = b"GCOL".to_vec();
    h.extend([1u8, 0, 0, 0]);
    h.extend((size as u64).to_le_bytes());
    for (i, o) in objects.iter().enumerate() {
        h.extend((i as u16 + 1).to_le_bytes());
        h.extend([0u8; 6]);
        h.extend((o.len() as u64).to_le_bytes());
        h.extend(*o);
        h.resize(pad(h.len()), 0);
    }
    h.extend([0u8; 8]);
    h.extend(((size - h.len() + 8) as u64).to_le_bytes());
    h.resize(size, 0);
    h
}
