//! Element types the native HDF5 reader admits: little-endian numerics, h5py's bool enum and
//! h5py's `{r, i}` complex compounds. Any other HDF5 type is `Unsupported`, never approximated.

use super::hdf5::{Error, Result};
use hdf5_reader::{ByteOrder, Datatype};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    C64,
    C128,
}

impl Elem {
    pub fn size(self) -> usize {
        match self {
            Elem::Bool | Elem::I8 | Elem::U8 => 1,
            Elem::I16 | Elem::U16 => 2,
            Elem::I32 | Elem::U32 | Elem::F32 => 4,
            Elem::I64 | Elem::U64 | Elem::F64 | Elem::C64 => 8,
            Elem::C128 => 16,
        }
    }
}

fn is_le(order: &ByteOrder, size: u8) -> bool {
    size == 1 || matches!(order, ByteOrder::LittleEndian)
}

fn float_of(dt: &Datatype) -> Option<u8> {
    match dt {
        Datatype::FloatingPoint { size, byte_order } if is_le(byte_order, *size) => Some(*size),
        _ => None,
    }
}

/// The element type, or `Unsupported` naming the HDF5 type that has no exact native read.
pub fn elem_of(dt: &Datatype) -> Result<Elem> {
    let e = match dt {
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } if is_le(byte_order, *size) => match (size, signed) {
            (1, true) => Elem::I8,
            (1, false) => Elem::U8,
            (2, true) => Elem::I16,
            (2, false) => Elem::U16,
            (4, true) => Elem::I32,
            (4, false) => Elem::U32,
            (8, true) => Elem::I64,
            (8, false) => Elem::U64,
            _ => return Err(Error::Unsupported(format!("integer type {dt:?}"))),
        },
        Datatype::FloatingPoint { size: 4, .. } if float_of(dt).is_some() => Elem::F32,
        Datatype::FloatingPoint { size: 8, .. } if float_of(dt).is_some() => Elem::F64,
        Datatype::Enum { base, members } if h5py_bool(base, members) => Elem::Bool,
        Datatype::Compound { size, fields } if fields.len() == 2 => {
            let (r, i) = (&fields[0], &fields[1]);
            let w = float_of(&r.datatype).unwrap_or(0);
            let ok = r.name == "r"
                && i.name == "i"
                && r.byte_offset == 0
                && float_of(&i.datatype) == Some(w)
                && i.byte_offset == u32::from(w)
                && *size == 2 * u32::from(w);
            match (ok, w) {
                (true, 4) => Elem::C64,
                (true, 8) => Elem::C128,
                _ => return Err(Error::Unsupported(format!("compound type {dt:?}"))),
            }
        }
        _ => return Err(Error::Unsupported(format!("datatype {dt:?}"))),
    };
    Ok(e)
}

fn h5py_bool(base: &Datatype, members: &[hdf5_reader::EnumMember]) -> bool {
    let byte = matches!(base, Datatype::FixedPoint { size: 1, .. });
    let names: Vec<(&str, &[u8])> = members
        .iter()
        .map(|m| (m.name.as_str(), &m.value[..]))
        .collect();
    byte && names == [("FALSE", &[0u8][..]), ("TRUE", &[1u8][..])]
}
