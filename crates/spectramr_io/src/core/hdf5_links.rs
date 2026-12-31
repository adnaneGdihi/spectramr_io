//! The links of an HDF5 group as stored: hard (an object header address, so two names can share
//! one object), soft (a path) and external (a file and a path). The group walk of `hdf5_list`
//! lists only the links that resolve to a group or dataset; this reads the link messages of a
//! compact group, the fractal heap of a dense one and the symbol table of an old-style one, as
//! they are.
//!
//! Peak memory: the group's object header, its link heap records or its symbol table nodes.

use super::hdf5::{Error, Open, Result, fmt_err};
use super::hdf5_list::{group_at, trimmed};
use hdf5_reader::fractal_heap::{FractalHeap, FractalHeapDirectBlockCache};
use hdf5_reader::io::Cursor;
use hdf5_reader::local_heap::LocalHeap;
use hdf5_reader::messages::HdfMessage;
use hdf5_reader::messages::link::LinkTarget;
use hdf5_reader::messages::link::{self, LinkMessage};
use hdf5_reader::symbol_table::SymbolTableNode;
use hdf5_reader::{btree_v1, btree_v2};

#[derive(Debug, Clone, PartialEq)]
pub enum Target {
    Hard(u64),
    Soft(String),
    External { file: String, path: String },
}

#[derive(Debug, Clone)]
pub struct Link {
    pub name: String,
    pub target: Target,
}

fn of_message(l: &LinkMessage) -> Link {
    Link {
        name: l.name.clone(),
        target: match &l.target {
            LinkTarget::Hard { address } => Target::Hard(*address),
            LinkTarget::Soft { path } => Target::Soft(path.clone()),
            LinkTarget::External { filename, path } => Target::External {
                file: filename.clone(),
                path: path.clone(),
            },
        },
    }
}

/// The messages a dense group's links or a dense object's attributes are stored as: the objects
/// of the fractal heap at `heap_at` that the B-tree at `index_at` lists.
pub(super) fn heap_objects(open: &Open, heap_at: u64, index_at: u64) -> Result<Vec<Vec<u8>>> {
    let h5 = open.h5();
    let (o, l) = (h5.superblock().offset_size, h5.superblock().length_size);
    let st = h5.storage();
    let heap = FractalHeap::parse_at_storage(st, heap_at, o, l).map_err(fmt_err)?;
    let header = btree_v2::BTreeV2Header::parse_at_storage(st, index_at, o, l).map_err(fmt_err)?;
    let records = btree_v2::collect_btree_v2_records_storage(st, &header, o, l, None, &[], None)
        .map_err(fmt_err)?;
    let mut cache = FractalHeapDirectBlockCache::default();
    let mut out = Vec::with_capacity(records.len());
    for r in &records {
        let (btree_v2::BTreeV2Record::LinkNameHash { heap_id, .. }
        | btree_v2::BTreeV2Record::CreationOrder { heap_id, .. }
        | btree_v2::BTreeV2Record::AttributeNameHash { heap_id, .. }) = r
        else {
            continue;
        };
        let bytes = heap
            .get_object_storage_cached_with_registry(heap_id, st, o, l, &mut cache, None)
            .map_err(fmt_err)?;
        out.push(bytes);
    }
    Ok(out)
}

fn dense(open: &Open, heap_at: u64, index_at: u64) -> Result<Vec<Link>> {
    let sb = open.h5().superblock();
    let (o, l) = (sb.offset_size, sb.length_size);
    heap_objects(open, heap_at, index_at)?
        .iter()
        .map(|b| {
            let msg = link::parse(&mut Cursor::new(b), o, l, b.len()).map_err(fmt_err)?;
            Ok(of_message(&msg))
        })
        .collect()
}

fn old_style(open: &Open, btree: u64, heap_at: u64) -> Result<Vec<Link>> {
    let h5 = open.h5();
    let (o, l) = (h5.superblock().offset_size, h5.superblock().length_size);
    let st = h5.storage();
    let heap = LocalHeap::parse_at_storage(st, heap_at, o, l).map_err(fmt_err)?;
    let leaves = btree_v1::collect_btree_v1_leaves_storage(st, btree, o, l, None, &[], None)
        .map_err(fmt_err)?;
    let mut out = Vec::new();
    for (_, node_at) in leaves {
        let head = st.read_range(node_at, 8).map_err(fmt_err)?;
        let n = usize::from(u16::from_le_bytes([head[6], head[7]]));
        let len = 8 + n * (2 * usize::from(o) + 4 + 4 + 16);
        let bytes = st.read_range(node_at, len).map_err(fmt_err)?;
        let node =
            SymbolTableNode::parse(&mut Cursor::new(bytes.as_ref()), o, l).map_err(fmt_err)?;
        for e in node.entries {
            let name = heap
                .get_string_storage(e.link_name_offset, st)
                .map_err(fmt_err)?;
            let target = match e.cache_type {
                2 => {
                    let at = u32::from_le_bytes([
                        e.scratch[0],
                        e.scratch[1],
                        e.scratch[2],
                        e.scratch[3],
                    ]);
                    Target::Soft(
                        heap.get_string_storage(u64::from(at), st)
                            .map_err(fmt_err)?,
                    )
                }
                _ => Target::Hard(e.object_header_address),
            };
            out.push(Link { name, target });
        }
    }
    Ok(out)
}

/// The links of the group at `group` (`""` is the root), in storage order.
pub fn links(open: &Open, group: &str) -> Result<Vec<Link>> {
    let g = group_at(open, group)?;
    let h5 = open.h5();
    let offset_size = h5.superblock().offset_size;
    let header = h5.get_or_parse_header(g.address()).map_err(fmt_err)?;
    let mut out = Vec::new();
    for m in &header.messages {
        match m {
            HdfMessage::Link(l) => out.push(of_message(l)),
            HdfMessage::LinkInfo(li)
                if !Cursor::is_undefined_offset(li.fractal_heap_address, offset_size) =>
            {
                out.extend(dense(
                    open,
                    li.fractal_heap_address,
                    li.btree_name_index_address,
                )?);
            }
            HdfMessage::SymbolTable(s) => {
                out.extend(old_style(open, s.btree_address, s.heap_address)?)
            }
            _ => {}
        }
    }
    Ok(out)
}

/// `Unsupported` unless every link of `group` is a hard link to a distinct object: a copy would
/// drop a soft or external link and turn an alias into a second object.
pub fn require_hard(open: &Open, group: &str) -> Result<()> {
    let at = |name: &str| match trimmed(group).as_str() {
        "" => name.to_string(),
        g => format!("{g}/{name}"),
    };
    let mut seen: std::collections::HashMap<u64, String> = std::collections::HashMap::new();
    for l in links(open, group)? {
        match l.target {
            Target::Hard(a) => match seen.get(&a) {
                Some(first) => {
                    return Err(Error::Unsupported(format!(
                        "HDF5 copy: {}: a hard link to the object of '{first}'",
                        at(&l.name)
                    )));
                }
                None => {
                    seen.insert(a, l.name);
                }
            },
            Target::Soft(p) => {
                return Err(Error::Unsupported(format!(
                    "HDF5 copy: {}: a soft link to {p:?}",
                    at(&l.name)
                )));
            }
            Target::External { file, path } => {
                return Err(Error::Unsupported(format!(
                    "HDF5 copy: {}: an external link to {file:?}:{path:?}",
                    at(&l.name)
                )));
            }
        }
    }
    Ok(())
}
