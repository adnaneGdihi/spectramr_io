//! Element types beyond the numeric ones the HDF5 writer takes from `DType`: fixed-length
//! strings, variable-length strings and sequences, array members and compounds (ISMRMRD's
//! acquisition records, MATLAB v7.3's `{real, imag}` pairs). A [`Ty`] encodes to the datatype
//! message libhdf5 reads (compound version 3, array version 3) and says where its
//! variable-length slots sit inside one element, which the writer fills with heap references.

use super::dtype::DType;
use super::error::{Error, Result};
use super::hdf5_types::{elem_of, type_message, vlen_string_message};
use hdf5_reader::{Datatype, StringEncoding, StringPadding, StringSize, VarLenKind};

#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    /// A numeric or bool element and whether its bytes are big-endian.
    Num(DType, bool),
    /// A fixed-length string of `n` bytes, NUL-padded (numpy `S{n}`).
    Fixed(usize),
    /// A variable-length string (`str` as UTF-8, `bytes` as ASCII).
    Str {
        utf8: bool,
    },
    /// A variable-length sequence of a fixed-size element type.
    Seq(Box<Ty>),
    /// A fixed-shape array member.
    Array(Box<Ty>, Vec<usize>),
    Compound {
        size: usize,
        fields: Vec<Field>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    pub offset: usize,
    pub ty: Ty,
}

/// One variable-length value inside an element: where its 16-byte reference sits and how many
/// bytes one of its items takes (the length stored is a count of items).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slot {
    pub at: usize,
    pub item: usize,
}

impl Ty {
    pub fn size(&self) -> usize {
        match self {
            Ty::Num(d, _) => d.size(),
            Ty::Fixed(n) => *n,
            Ty::Str { .. } | Ty::Seq(_) => 16,
            Ty::Array(base, dims) => base.size() * dims.iter().product::<usize>(),
            Ty::Compound { size, .. } => *size,
        }
    }

    /// The variable-length slots of one element, in byte order, offset by `base`.
    pub fn slots(&self, base: usize, out: &mut Vec<Slot>) -> Result<()> {
        match self {
            Ty::Num(..) | Ty::Fixed(_) => {}
            Ty::Str { .. } => out.push(Slot { at: base, item: 1 }),
            Ty::Seq(item) => {
                if item.has_vlen() {
                    return Err(Error::Unsupported(
                        "a variable-length sequence of variable-length values".into(),
                    ));
                }
                out.push(Slot {
                    at: base,
                    item: item.size(),
                });
            }
            Ty::Array(elem, dims) => {
                let n: usize = dims.iter().product();
                for i in 0..n {
                    elem.slots(base + i * elem.size(), out)?;
                }
            }
            Ty::Compound { fields, .. } => {
                for f in fields {
                    f.ty.slots(base + f.offset, out)?;
                }
            }
        }
        Ok(())
    }

    pub fn has_vlen(&self) -> bool {
        match self {
            Ty::Num(..) | Ty::Fixed(_) => false,
            Ty::Str { .. } | Ty::Seq(_) => true,
            Ty::Array(base, _) => base.has_vlen(),
            Ty::Compound { fields, .. } => fields.iter().any(|f| f.ty.has_vlen()),
        }
    }

    /// Refuses what libhdf5 or h5py refuses: empty or repeated field names, members outside the
    /// element or overlapping, zero-sized types.
    pub fn check(&self, what: &str) -> Result<()> {
        match self {
            Ty::Num(d, big) => type_message(*d, *big).map(drop),
            Ty::Fixed(0) => Err(Error::Value(format!(
                "{what}: zero-length strings are not supported"
            ))),
            Ty::Fixed(n) if u32::try_from(*n).is_err() => {
                Err(Error::Value(format!("{what}: string of {n} bytes")))
            }
            Ty::Fixed(_) | Ty::Str { .. } => Ok(()),
            Ty::Seq(base) => base.check(what),
            Ty::Array(base, dims) => {
                if dims.is_empty() || dims.len() > 32 || dims.contains(&0) {
                    return Err(Error::Value(format!(
                        "{what}: array member dimensions {dims:?}"
                    )));
                }
                base.check(what)
            }
            Ty::Compound { size, fields } => {
                if fields.is_empty() || fields.len() > usize::from(u16::MAX) || *size == 0 {
                    return Err(Error::Value(format!(
                        "{what}: a compound needs between 1 and 65535 fields"
                    )));
                }
                let mut spans: Vec<(usize, usize)> = Vec::with_capacity(fields.len());
                for (i, f) in fields.iter().enumerate() {
                    if f.name.is_empty() || f.name.contains('\0') {
                        return Err(Error::Value(format!(
                            "{what}: field name {:?} is empty or has a NUL",
                            f.name
                        )));
                    }
                    if fields[..i].iter().any(|g| g.name == f.name) {
                        return Err(Error::Value(format!(
                            "{what}: field name {:?} repeats",
                            f.name
                        )));
                    }
                    f.ty.check(what)?;
                    let end = f.offset + f.ty.size();
                    if end > *size {
                        return Err(Error::Value(format!(
                            "{what}: field {:?} ends at byte {end}, past the {size}-byte record",
                            f.name
                        )));
                    }
                    if spans.iter().any(|&(a, b)| f.offset < b && a < end) {
                        return Err(Error::Value(format!(
                            "{what}: field {:?} overlaps another",
                            f.name
                        )));
                    }
                    spans.push((f.offset, end));
                }
                Ok(())
            }
        }
    }

    /// The datatype message (after the checks of [`Ty::check`]).
    pub fn message(&self) -> Result<Vec<u8>> {
        let size = |n: usize| (n as u32).to_le_bytes();
        Ok(match self {
            Ty::Num(d, big) => type_message(*d, *big)?,
            Ty::Fixed(n) => {
                let mut m = vec![0x13, 0x01, 0, 0];
                m.extend(size(*n));
                m
            }
            Ty::Str { utf8 } => vlen_string_message(*utf8),
            Ty::Seq(base) => {
                let mut m = vec![0x19, 0, 0, 0];
                m.extend(size(16));
                m.extend(base.message()?);
                m
            }
            Ty::Array(base, dims) => {
                let mut m = vec![0x3A, 0, 0, 0];
                m.extend(size(self.size()));
                m.push(dims.len() as u8);
                m.extend(dims.iter().flat_map(|&d| (d as u32).to_le_bytes()));
                m.extend(base.message()?);
                m
            }
            Ty::Compound { size: n, fields } => {
                let mut m = vec![0x36];
                m.extend((fields.len() as u16).to_le_bytes());
                m.push(0);
                m.extend(size(*n));
                // The offset takes the fewest bytes that hold the record size.
                let width = (1..=4).find(|w| *n < 1usize << (8 * w)).unwrap_or(4);
                for f in fields {
                    m.extend(f.name.as_bytes());
                    m.push(0);
                    m.extend(&(f.offset as u32).to_le_bytes()[..width]);
                    m.extend(f.ty.message()?);
                }
                m
            }
        })
    }
}

/// The writer's type for a file's datatype, `None` for what it does not write (big-endian
/// numerics, UTF-8 or space-padded fixed strings, enums beyond bool, opaque, references).
pub fn from_lib(dt: &Datatype) -> Option<Ty> {
    match dt {
        Datatype::String {
            size: StringSize::Fixed(n),
            encoding: StringEncoding::Ascii,
            padding: StringPadding::NullPad | StringPadding::NullTerminate,
        } => Some(Ty::Fixed(*n as usize)),
        Datatype::String {
            size: StringSize::Variable,
            encoding,
            ..
        }
        | Datatype::VarLen {
            kind: VarLenKind::String,
            encoding,
            ..
        } => Some(Ty::Str {
            utf8: matches!(encoding, StringEncoding::Utf8),
        }),
        Datatype::VarLen {
            kind: VarLenKind::Sequence,
            base,
            ..
        } => Some(Ty::Seq(Box::new(from_lib(base)?))),
        Datatype::Array { base, dims } => Some(Ty::Array(
            Box::new(from_lib(base)?),
            dims.iter().map(|&d| d as usize).collect(),
        )),
        Datatype::Compound { size, fields } => {
            if let Ok(d) = elem_of(dt) {
                return Some(Ty::Num(d, false));
            }
            let fields = fields
                .iter()
                .map(|f| {
                    Some(Field {
                        name: f.name.clone(),
                        offset: f.byte_offset as usize,
                        ty: from_lib(&f.datatype)?,
                    })
                })
                .collect::<Option<Vec<_>>>()?;
            Some(Ty::Compound {
                size: *size as usize,
                fields,
            })
        }
        other => elem_of(other).ok().map(|d| Ty::Num(d, false)),
    }
}

#[cfg(test)]
#[path = "hdf5_ty_tests.rs"]
mod tests;
