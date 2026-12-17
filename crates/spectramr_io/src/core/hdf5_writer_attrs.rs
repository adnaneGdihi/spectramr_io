//! Attribute values as the HDF5 writer stores them (h5py's `attrs[k] = v`) and their messages.
//! Text values live in the global heap: `put_attrs` takes each one's reference from the heap's
//! `refs`, in the order [`texts`] lists them (which is the order they were pushed).

use super::dtype::DType;
use super::error::Result;
use super::hdf5_heap::{EMPTY, Ref};
use super::hdf5_ty::Ty;
use super::hdf5_types::{type_message, vlen_string_message};
use super::hdf5_writer_meta::Header;

/// An attribute's value as h5py stores it.
pub enum Attr<'a> {
    /// A variable-length string: `str` (UTF-8) or `bytes` (ASCII).
    Text { value: &'a [u8], utf8: bool },
    /// A 1-D array of variable-length strings (h5py's `attrs[k] = ["a", "b"]`).
    Texts { values: &'a [Vec<u8>], utf8: bool },
    /// A numeric scalar (`shape` empty) or array, its bytes in C order.
    Data {
        dtype: DType,
        big: bool,
        shape: &'a [usize],
        bytes: &'a [u8],
    },
    /// A scalar or array of a fixed-size element type beyond the numeric ones (numpy `S{n}`,
    /// compound), its bytes in C order. No variable-length member.
    Raw {
        ty: &'a Ty,
        shape: &'a [usize],
        bytes: &'a [u8],
    },
}

/// The heap strings of `list`, empty ones left out (libhdf5 stores those without an object).
pub fn texts<'a>(list: &'a [(&str, Attr)]) -> impl Iterator<Item = &'a [u8]> {
    list.iter()
        .flat_map(|(_, a)| match a {
            Attr::Text { value, .. } => std::slice::from_ref(value).to_vec(),
            Attr::Texts { values, .. } => values.iter().map(Vec::as_slice).collect(),
            Attr::Data { .. } | Attr::Raw { .. } => Vec::new(),
        })
        .filter(|v| !v.is_empty())
}

/// The attributes `list` into `h`; each non-empty text takes the next of `refs` from `*next`.
pub fn put_attrs(
    h: &mut Header,
    list: &[(&str, Attr)],
    refs: &[Ref],
    next: &mut usize,
) -> Result<()> {
    let mut take = |v: &[u8]| match v.is_empty() {
        true => EMPTY,
        false => {
            *next += 1;
            refs[*next - 1]
        }
    };
    for (name, a) in list {
        match a {
            Attr::Text { value, utf8 } => {
                h.str_attribute(name, &vlen_string_message(*utf8), take(value))?;
            }
            Attr::Texts { values, utf8 } => {
                let mut data = Vec::with_capacity(16 * values.len());
                for v in values.iter() {
                    data.extend(super::hdf5_heap::encode(take(v)));
                }
                h.attribute(name, &vlen_string_message(*utf8), &[values.len()], &data)?
            }
            Attr::Data {
                dtype,
                big,
                shape,
                bytes,
            } => h.attribute(name, &type_message(*dtype, *big)?, shape, bytes)?,
            Attr::Raw { ty, shape, bytes } => h.attribute(name, &ty.message()?, shape, bytes)?,
        }
    }
    Ok(())
}
