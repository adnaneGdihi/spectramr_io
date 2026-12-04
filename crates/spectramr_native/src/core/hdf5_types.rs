//! Element types the native HDF5 reader admits: little-endian numerics, h5py's bool enum and
//! h5py's `{r, i}` complex compounds. Any other HDF5 type is `Unsupported`, never approximated.

pub use super::dtype::DType;
use super::hdf5::{Error, Result};
use hdf5_reader::{ByteOrder, Datatype};

fn is_le(order: &ByteOrder, size: u8) -> bool {
    size == 1 || matches!(order, ByteOrder::LittleEndian)
}

fn float_of(dt: &Datatype) -> Option<u8> {
    match dt {
        Datatype::FloatingPoint { size, byte_order } if is_le(byte_order, *size) => Some(*size),
        _ => None,
    }
}

/// The element type with h5py's complex field names (`r`, `i`).
pub fn elem_of(dt: &Datatype) -> Result<DType> {
    elem_of_named(dt, ("r", "i"))
}

/// The element type, or `Unsupported` naming the HDF5 type that has no exact native read. A
/// two-field compound is complex when its fields are named `pair` (`("r", "i")` for h5py,
/// `("real", "imag")` for MATLAB v7.3).
pub fn elem_of_named(dt: &Datatype, pair: (&str, &str)) -> Result<DType> {
    let e = match dt {
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } if is_le(byte_order, *size) => match (size, signed) {
            (1, true) => DType::I8,
            (1, false) => DType::U8,
            (2, true) => DType::I16,
            (2, false) => DType::U16,
            (4, true) => DType::I32,
            (4, false) => DType::U32,
            (8, true) => DType::I64,
            (8, false) => DType::U64,
            _ => return Err(Error::Unsupported(format!("integer type {dt:?}"))),
        },
        Datatype::FloatingPoint { size: 4, .. } if float_of(dt).is_some() => DType::F32,
        Datatype::FloatingPoint { size: 8, .. } if float_of(dt).is_some() => DType::F64,
        Datatype::Enum { base, members } if h5py_bool(base, members) => DType::Bool,
        Datatype::Compound { size, fields } if fields.len() == 2 => {
            let (r, i) = (&fields[0], &fields[1]);
            let w = float_of(&r.datatype).unwrap_or(0);
            let ok = r.name == pair.0
                && i.name == pair.1
                && r.byte_offset == 0
                && float_of(&i.datatype) == Some(w)
                && i.byte_offset == u32::from(w)
                && *size == 2 * u32::from(w);
            match (ok, w) {
                (true, 4) => DType::C64,
                (true, 8) => DType::C128,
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
