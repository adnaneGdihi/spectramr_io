//! Every attribute of an HDF5 group or dataset, compact or dense. `hdf5-reader` decodes them, but
//! of several attribute info messages it follows the last, while libhdf5 keeps the first up to
//! date. spectramr_io up to 0.1.3 wrote two of them to a group with attributes, so a group that
//! h5py then moved to dense storage read as one without attributes. The heaps `hdf5-reader`
//! passes over are read here.
//!
//! Peak memory: the attributes, and the global heap collections of the strings read here.

use super::hdf5::{Error, Open, Result, fmt_err};
use super::hdf5_links::heap_objects;
use hdf5_reader::dataset::Dataset;
use hdf5_reader::global_heap::GlobalHeapCollection;
use hdf5_reader::group::Group;
use hdf5_reader::io::Cursor;
use hdf5_reader::messages::HdfMessage;
use hdf5_reader::messages::attribute::{self, AttributeMessage};
use hdf5_reader::{Attribute, Datatype, StringSize, VarLenKind};
use std::collections::HashMap;

pub(super) fn of_group(open: &Open, g: &Group) -> Result<Vec<Attribute>> {
    with_passed_over(open, g.address(), g.attributes().map_err(fmt_err)?)
}

pub(super) fn of_dataset(open: &Open, ds: &Dataset) -> Result<Vec<Attribute>> {
    with_passed_over(open, ds.address(), ds.attributes())
}

/// `read` and the attributes in the heaps of all attribute info messages but the last.
fn with_passed_over(open: &Open, address: u64, mut read: Vec<Attribute>) -> Result<Vec<Attribute>> {
    let header = open.h5().get_or_parse_header(address).map_err(fmt_err)?;
    let offset_size = open.h5().superblock().offset_size;
    let infos: Vec<_> = header
        .messages
        .iter()
        .filter_map(|m| match m {
            HdfMessage::AttributeInfo(i) => Some(i),
            _ => None,
        })
        .collect();
    let Some((last, others)) = infos.split_last() else {
        return Ok(read);
    };
    let mut seen = vec![last.fractal_heap_address];
    let mut heaps = HashMap::new();
    for i in others {
        let at = i.fractal_heap_address;
        if Cursor::is_undefined_offset(at, offset_size) || seen.contains(&at) {
            continue;
        }
        seen.push(at);
        for bytes in heap_objects(open, at, i.btree_name_index_address)? {
            let length_size = open.h5().superblock().length_size;
            let mut c = Cursor::new(&bytes);
            let msg = attribute::parse(&mut c, offset_size, length_size, bytes.len());
            read.push(of_message(open, msg.map_err(fmt_err)?, &mut heaps)?);
        }
    }
    Ok(read)
}

type Heaps = HashMap<u64, GlobalHeapCollection>;

fn of_message(open: &Open, m: AttributeMessage, heaps: &mut Heaps) -> Result<Attribute> {
    let count = m.dataspace.num_elements().map_err(fmt_err)? as usize;
    let mut a = Attribute::from_message(m);
    let text = matches!(
        a.datatype,
        Datatype::String {
            size: StringSize::Variable,
            ..
        } | Datatype::VarLen {
            kind: VarLenKind::String,
            ..
        }
    );
    if text {
        a.decoded_strings = Some(strings(open, &a, count, heaps)?);
    }
    Ok(a)
}

/// The `count` variable-length strings of `a`, whose bytes are references to the global heap.
fn strings(open: &Open, a: &Attribute, count: usize, heaps: &mut Heaps) -> Result<Vec<String>> {
    let sb = open.h5().superblock();
    let width = 8 + usize::from(sb.offset_size);
    let bad = |what: &str| Error::Io(format!("attribute {}: {what}", a.name));
    if a.raw_data.len() / width < count {
        return Err(bad("fewer strings than its shape"));
    }
    let mut out = Vec::with_capacity(count);
    for r in a.raw_data.chunks_exact(width).take(count) {
        let mut c = Cursor::new(r);
        c.skip(4).map_err(fmt_err)?;
        let at = c.read_offset(sb.offset_size).map_err(fmt_err)?;
        let index = c.read_u32_le().map_err(fmt_err)?;
        if index == 0 || Cursor::is_undefined_offset(at, sb.offset_size) {
            out.push(String::new());
            continue;
        }
        if let std::collections::hash_map::Entry::Vacant(e) = heaps.entry(at) {
            let st = open.h5().storage();
            e.insert(
                GlobalHeapCollection::parse_at_storage(st, at, sb.offset_size, sb.length_size)
                    .map_err(fmt_err)?,
            );
        }
        let object = u16::try_from(index)
            .ok()
            .and_then(|i| heaps[&at].get_object(i))
            .ok_or_else(|| bad("a string is missing from the global heap"))?;
        let one = Attribute {
            shape: Vec::new(),
            raw_data: object.data.clone(),
            decoded_strings: None,
            ..a.clone()
        };
        out.push(one.read_string().map_err(fmt_err)?);
    }
    Ok(out)
}
