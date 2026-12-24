//! Element types the native HDF5 reader admits: little-endian numerics (float16 included), h5py's
//! bool enum and h5py's `{r, i}` complex compounds. Any other HDF5 type is `Unsupported`, never approximated.
//! The writer's direction lives here too: `type_message` encodes exactly those types as libhdf5
//! does for h5py (the bytes of `h5t.py_create(dtype).encode()` after its 2-byte prefix).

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
        Datatype::FloatingPoint { size: 2, .. } if float_of(dt).is_some() => DType::F16,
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

/// Datatype message (version 1) of an integer, big-endian when `big` (bit 0 of the class bits).
fn int_message(size: u32, signed: bool, big: bool) -> Vec<u8> {
    let mut m = vec![0x10, u8::from(big) | if signed { 0x08 } else { 0 }, 0, 0];
    m.extend(size.to_le_bytes());
    m.extend(0u16.to_le_bytes());
    m.extend((size as u16 * 8).to_le_bytes());
    m
}

/// Datatype message of an IEEE float: (size, exponent bits, mantissa bits), big-endian when `big`.
fn float_message(size: u32, exp: u8, mant: u8, big: bool) -> Vec<u8> {
    let bits = size as u16 * 8;
    let mut m = vec![0x11, 0x20 | u8::from(big), (bits - 1) as u8, 0];
    m.extend(size.to_le_bytes());
    m.extend(0u16.to_le_bytes());
    m.extend(bits.to_le_bytes());
    m.extend([mant, exp, 0, mant]);
    m.extend(((1u32 << (exp - 1)) - 1).to_le_bytes());
    m
}

/// A NUL-terminated name padded to a multiple of 8 bytes (version-1 compound and enum names).
fn name8(m: &mut Vec<u8>, name: &str) {
    m.extend(name.as_bytes());
    m.resize(m.len() + 8 - name.len() % 8, 0);
}

/// h5py's complex: a version-1 compound of fields `r` and `i`, each a `part` float.
fn complex_message(part: Vec<u8>, width: u32) -> Vec<u8> {
    let mut m = vec![0x16, 2, 0, 0];
    m.extend((2 * width).to_le_bytes());
    for (name, offset) in [("r", 0), ("i", width)] {
        name8(&mut m, name);
        m.extend(offset.to_le_bytes());
        m.extend([0u8; 28]);
        m.extend(&part);
    }
    m
}

/// h5py's bool: an enum over int8 with members `FALSE` = 0 and `TRUE` = 1.
fn bool_message() -> Vec<u8> {
    let mut m = vec![0x18, 2, 0, 0];
    m.extend(1u32.to_le_bytes());
    m.extend(int_message(1, true, false));
    name8(&mut m, "FALSE");
    name8(&mut m, "TRUE");
    m.extend([0, 1]);
    m
}

/// The datatype message h5py writes for `dtype` in its byte order (`big`; one-byte types have
/// none); a type the reader refuses is refused here too.
pub fn type_message(dtype: DType, big: bool) -> Result<Vec<u8>> {
    let b = big && dtype.size() > 1;
    let m = match dtype {
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => {
            int_message(dtype.size() as u32, true, b)
        }
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => {
            int_message(dtype.size() as u32, false, b)
        }
        DType::F16 => float_message(2, 5, 10, b),
        DType::F32 => float_message(4, 8, 23, b),
        DType::F64 => float_message(8, 11, 52, b),
        DType::C64 => complex_message(float_message(4, 8, 23, b), 4),
        DType::C128 => complex_message(float_message(8, 11, 52, b), 8),
        DType::Bool => bool_message(),
        other => {
            return Err(Error::Unsupported(format!(
                "{other:?}: the native HDF5 reader has no exact read of it"
            )));
        }
    };
    Ok(m)
}

/// The datatype message of h5py's `str` (UTF-8) or `bytes` (ASCII) attribute: a variable-length
/// string.
pub fn vlen_string_message(utf8: bool) -> Vec<u8> {
    let mut m = vec![0x19, 0x01, u8::from(utf8), 0];
    m.extend(16u32.to_le_bytes());
    m.extend(int_message(1, false, false));
    m
}

#[cfg(test)]
#[path = "hdf5_types_tests.rs"]
mod tests;

/// numpy's spelling of `dt` as h5py's `Dataset.dtype` gives it, for a listing: every type
/// `elem_of` reads, big-endian numerics and complex, `|S{n}` for fixed and `|O` for
/// variable-length strings, an enum as its base. `None` for every other type (compound, array,
/// vlen sequence, opaque, reference), which h5py spells as a structured or object dtype.
pub fn numpy_spelling(dt: &Datatype) -> Option<String> {
    use hdf5_reader::StringSize;
    let is_big = |order: &ByteOrder| !matches!(order, ByteOrder::LittleEndian);
    let (elem, big) = match dt {
        Datatype::String {
            size: StringSize::Fixed(n),
            ..
        } => return Some(format!("|S{n}")),
        Datatype::String { .. } => return Some("|O".into()),
        Datatype::VarLen {
            kind: hdf5_reader::VarLenKind::String,
            ..
        } => return Some("|O".into()),
        Datatype::Enum { base, members } if !h5py_bool(base, members) => {
            return numpy_spelling(base);
        }
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } => (
            elem_of(&Datatype::FixedPoint {
                size: *size,
                signed: *signed,
                byte_order: ByteOrder::LittleEndian,
            }),
            is_big(byte_order),
        ),
        Datatype::FloatingPoint { size, byte_order } => (
            elem_of(&Datatype::FloatingPoint {
                size: *size,
                byte_order: ByteOrder::LittleEndian,
            }),
            is_big(byte_order),
        ),
        Datatype::Compound { fields, .. } if fields.len() == 2 => {
            let big = |f: &hdf5_reader::CompoundField| match &f.datatype {
                Datatype::FloatingPoint { byte_order, .. } => is_big(byte_order),
                _ => false,
            };
            let mut flipped = dt.clone();
            if let Datatype::Compound { fields, .. } = &mut flipped {
                for f in fields.iter_mut() {
                    if let Datatype::FloatingPoint { byte_order, .. } = &mut f.datatype {
                        *byte_order = ByteOrder::LittleEndian;
                    }
                }
            }
            (elem_of(&flipped), big(&fields[0]) && big(&fields[1]))
        }
        _ => (elem_of(dt), false),
    };
    super::npy_writer::descr(elem.ok()?, big).ok()
}
