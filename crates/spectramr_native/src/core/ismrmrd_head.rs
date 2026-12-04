//! The ISMRMRD acquisition table: the `head` / `traj` / `data` compound of `/<group>/data`,
//! located by field name in the file's own datatype (the C library and h5py lay it out
//! differently, so no offset is assumed), and decoded row by row from the raw table bytes.
//! Every field read is checked for name, width, signedness, byte order and array shape.

use super::error::{Error, Result};
use hdf5_reader::messages::datatype::VarLenKind;
use hdf5_reader::{ByteOrder, Datatype, messages::datatype::CompoundField};

/// `(base, signed-or-float, width)` of a little-endian scalar field.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    U,
    I,
    F,
}

fn scalar_of(dt: &Datatype) -> Option<(Kind, usize)> {
    let le = |o: &ByteOrder, s: u8| s == 1 || matches!(o, ByteOrder::LittleEndian);
    match dt {
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } if le(byte_order, *size) => {
            Some((if *signed { Kind::I } else { Kind::U }, usize::from(*size)))
        }
        Datatype::FloatingPoint { size, byte_order } if le(byte_order, *size) => {
            Some((Kind::F, usize::from(*size)))
        }
        _ => None,
    }
}

fn find<'a>(fields: &'a [CompoundField], name: &str, at: &str) -> Result<&'a CompoundField> {
    fields
        .iter()
        .find(|f| f.name == name)
        .ok_or_else(|| Error::Value(format!("ISMRMRD {at} compound has no field '{name}'")))
}

/// Byte offset (within the record) of field `name` of `kind`×`width`, `n` elements long.
fn field(
    fields: &[CompoundField],
    base: usize,
    rec: usize,
    name: &str,
    (kind, width, n): (Kind, usize, usize),
) -> Result<usize> {
    let f = find(fields, name, "acquisition header")?;
    let elem = match &f.datatype {
        Datatype::Array { base, dims } if n > 1 && dims.as_slice() == [n as u64] => base,
        dt if n == 1 => dt,
        dt => return Err(Error::Unsupported(format!("ISMRMRD field {name}: {dt:?}"))),
    };
    if scalar_of(elem) != Some((kind, width)) {
        return Err(Error::Unsupported(format!(
            "ISMRMRD field {name}: {:?} is not the standard type",
            f.datatype
        )));
    }
    let off = base
        .checked_add(f.byte_offset as usize)
        .filter(|o| o.checked_add(width * n).is_some_and(|e| e <= rec))
        .ok_or_else(|| Error::Value(format!("ISMRMRD field {name} lies outside its record")))?;
    Ok(off)
}

const U16: (Kind, usize, usize) = (Kind::U, 2, 1);
const IDX: [&str; 9] = [
    "kspace_encode_step_1",
    "kspace_encode_step_2",
    "average",
    "slice",
    "contrast",
    "phase",
    "repetition",
    "set",
    "segment",
];

/// Offsets of every field the reader uses, resolved once per open.
pub struct Table {
    pub rec: usize,
    ref_size: usize,
    offset_size: usize,
    traj: usize,
    data: usize,
    flags: usize,
    ns: usize,
    avail: usize,
    active: usize,
    mask: usize,
    pre: usize,
    post: usize,
    center: usize,
    esr: usize,
    td: usize,
    sample_time: usize,
    scan_counter: usize,
    stamp: usize,
    dirs: [usize; 4],
    idx: [usize; 9],
}

/// A variable-length reference: element count, global heap collection address, object index.
#[derive(Clone, Copy, Debug, Default)]
pub struct VRef {
    pub count: u32,
    pub addr: u64,
    pub index: u32,
}

/// One row of the table, decoded.
#[derive(Clone, Debug, Default)]
pub struct Acq {
    pub row: usize,
    pub flags: u64,
    pub ns: u16,
    pub avail: u16,
    pub active: u16,
    pub mask: [u64; 16],
    pub pre: u16,
    pub post: u16,
    pub center: u16,
    pub esr: u16,
    pub td: u16,
    pub sample_time_us: f32,
    pub scan_counter: u32,
    pub stamp: u32,
    /// position, read_dir, phase_dir, slice_dir.
    pub dirs: [[f32; 3]; 4],
    /// `idx` in [`IDX_NAMES`] order.
    pub idx: [u16; 9],
    pub traj: VRef,
    pub data: VRef,
}

pub const IDX_NAMES: [&str; 9] = IDX;

fn vlen_f32(fields: &[CompoundField], name: &str, rec: usize, ref_size: usize) -> Result<usize> {
    let f = find(fields, name, "acquisition")?;
    let ok = matches!(&f.datatype, Datatype::VarLen { base, kind: VarLenKind::Sequence, .. }
        if scalar_of(base) == Some((Kind::F, 4)));
    if !ok {
        return Err(Error::Unsupported(format!(
            "ISMRMRD field {name}: {:?} is not a variable-length float32 sequence",
            f.datatype
        )));
    }
    let off = f.byte_offset as usize;
    if off.checked_add(ref_size).is_none_or(|e| e > rec) {
        return Err(Error::Value(format!(
            "ISMRMRD field {name} lies outside its record"
        )));
    }
    Ok(off)
}

impl Table {
    /// The field offsets of `dt`, the datatype of `/<group>/data`.
    pub fn new(dt: &Datatype, offset_size: u8) -> Result<Self> {
        let Datatype::Compound { size, fields } = dt else {
            return Err(Error::Value(format!(
                "ISMRMRD data is not a compound: {dt:?}"
            )));
        };
        let rec = *size as usize;
        let offset_size = usize::from(offset_size);
        if !matches!(offset_size, 2 | 4 | 8) {
            return Err(Error::Value(format!("HDF5 offset size {offset_size}")));
        }
        let ref_size = 8 + offset_size;
        let head = find(fields, "head", "acquisition")?;
        let Datatype::Compound { fields: h, .. } = &head.datatype else {
            return Err(Error::Value("ISMRMRD head is not a compound".into()));
        };
        let hb = head.byte_offset as usize;
        let f = |name, spec| field(h, hb, rec, name, spec);
        let idx_f = find(h, "idx", "acquisition header")?;
        let Datatype::Compound { fields: ix, .. } = &idx_f.datatype else {
            return Err(Error::Value("ISMRMRD idx is not a compound".into()));
        };
        let ib = hb + idx_f.byte_offset as usize;
        let mut idx = [0; 9];
        for (k, name) in IDX.iter().enumerate() {
            idx[k] = field(ix, ib, rec, name, U16)?;
        }
        let v3 = (Kind::F, 4, 3);
        Ok(Table {
            rec,
            ref_size,
            offset_size,
            traj: vlen_f32(fields, "traj", rec, ref_size)?,
            data: vlen_f32(fields, "data", rec, ref_size)?,
            flags: f("flags", (Kind::U, 8, 1))?,
            ns: f("number_of_samples", U16)?,
            avail: f("available_channels", U16)?,
            active: f("active_channels", U16)?,
            mask: f("channel_mask", (Kind::U, 8, 16))?,
            pre: f("discard_pre", U16)?,
            post: f("discard_post", U16)?,
            center: f("center_sample", U16)?,
            esr: f("encoding_space_ref", U16)?,
            td: f("trajectory_dimensions", U16)?,
            sample_time: f("sample_time_us", (Kind::F, 4, 1))?,
            scan_counter: f("scan_counter", (Kind::U, 4, 1))?,
            stamp: f("acquisition_time_stamp", (Kind::U, 4, 1))?,
            dirs: [
                f("position", v3)?,
                f("read_dir", v3)?,
                f("phase_dir", v3)?,
                f("slice_dir", v3)?,
            ],
            idx,
        })
    }

    /// Row `row` of the raw table `rec` bytes. Offsets were bounded by `rec` in `new`.
    pub fn decode(&self, row: usize, rec: &[u8]) -> Result<Acq> {
        let b = |at: usize, n: usize| {
            rec.get(at..at + n)
                .ok_or_else(|| Error::Value("ISMRMRD record is shorter than its datatype".into()))
        };
        let u = |at: usize, n: usize| -> Result<u64> {
            let mut w = [0u8; 8];
            w[..n].copy_from_slice(b(at, n)?);
            Ok(u64::from_le_bytes(w))
        };
        let u16_ = |at| u(at, 2).map(|v| v as u16);
        let f32_ = |at| u(at, 4).map(|v| f32::from_bits(v as u32));
        let vref = |at: usize| -> Result<VRef> {
            Ok(VRef {
                count: u(at, 4)? as u32,
                addr: u(at + 4, self.offset_size)?,
                index: u(at + 4 + self.offset_size, 4)? as u32,
            })
        };
        let mut a = Acq {
            row,
            flags: u(self.flags, 8)?,
            ns: u16_(self.ns)?,
            avail: u16_(self.avail)?,
            active: u16_(self.active)?,
            pre: u16_(self.pre)?,
            post: u16_(self.post)?,
            center: u16_(self.center)?,
            esr: u16_(self.esr)?,
            td: u16_(self.td)?,
            sample_time_us: f32_(self.sample_time)?,
            scan_counter: u(self.scan_counter, 4)? as u32,
            stamp: u(self.stamp, 4)? as u32,
            traj: vref(self.traj)?,
            data: vref(self.data)?,
            ..Acq::default()
        };
        debug_assert!(self.ref_size == 8 + self.offset_size);
        for (w, m) in a.mask.iter_mut().enumerate() {
            *m = u(self.mask + 8 * w, 8)?;
        }
        for (d, &off) in self.dirs.iter().enumerate() {
            for (k, v) in a.dirs[d].iter_mut().enumerate() {
                *v = f32_(off + 4 * k)?;
            }
        }
        for (k, &off) in self.idx.iter().enumerate() {
            a.idx[k] = u16_(off)?;
        }
        Ok(a)
    }
}
