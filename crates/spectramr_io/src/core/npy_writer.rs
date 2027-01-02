//! `.npy` as `numpy.save` writes it, byte for byte: the sorted dict header with numpy's growth
//! padding, aligned to 64 bytes, format 1.0 unless the header needs 2.0; `fortran_order` when the
//! array is Fortran- but not C-contiguous (its bytes then go out in Fortran order), else C order
//! (a strided array is gathered). The element bytes are written as held, so a big-endian array
//! keeps `>` in its descr, as numpy does. Type codes are `dtype::NPY_CODES`, the reader's table.
//!
//! Peak memory: the header + one gather chunk (`publish::BUF`); none for a contiguous array.
//! Refused, by name: bfloat16 (numpy has no such dtype). Object, datetime and structured arrays
//! never reach here: the binding admits numeric and text dtypes only.

use super::dtype::{DType, NPY_CODES};
use super::error::{Error, Result};
use super::publish::{BUF, put, write_err};
use super::shape;
use super::strided::View;
use std::io::Write;

const MAGIC: &[u8] = b"\x93NUMPY";
const ALIGN: usize = 64;
/// numpy's `GROWTH_AXIS_MAX_DIGITS`: spare spaces so the growth axis can be rewritten in place.
const GROWTH_DIGITS: usize = 21;

/// numpy's `descr` of `dtype` held in the given byte order.
pub fn descr(dtype: DType, big: bool) -> Result<String> {
    let code = NPY_CODES
        .iter()
        .find(|r| r.1 == dtype)
        .map(|r| r.0)
        .ok_or_else(|| Error::Type(format!("npy has no dtype {}", dtype.name())))?;
    let order = match (dtype.size(), big) {
        (1, _) => '|',
        (_, true) => '>',
        (_, false) => '<',
    };
    Ok(format!("{order}{code}"))
}

/// What an array's elements are in the file: numpy's `descr` and their size in bytes.
#[derive(Clone, Debug)]
pub struct Elem {
    descr: String,
    size: usize,
}

impl Elem {
    pub fn numeric(dtype: DType, big: bool) -> Result<Self> {
        Ok(Elem {
            descr: descr(dtype, big)?,
            size: dtype.size(),
        })
    }

    /// Fixed-width text of `size` bytes under numpy's own `descr` (`<U3`, `|S3`).
    pub fn text(descr: String, size: usize) -> Self {
        Elem { descr, size }
    }
}

/// The whole header (magic, version, length, dict, padding, newline) numpy writes.
pub fn header(descr: &str, fortran: bool, shape: &[usize]) -> Result<Vec<u8>> {
    let mut dict = format!(
        "{{'descr': '{}', 'fortran_order': {}, 'shape': {}, }}",
        descr,
        if fortran { "True" } else { "False" },
        shape::repr(shape)
    );
    let growth = if fortran { shape.last() } else { shape.first() };
    if let Some(n) = growth {
        let digits = n.to_string().len();
        dict.push_str(&" ".repeat(GROWTH_DIGITS.saturating_sub(digits)));
    }
    let hlen = dict.len() + 1;
    for (major, prefix) in [(1u8, 2usize), (2, 4)] {
        let pad = ALIGN - (MAGIC.len() + 2 + prefix + hlen) % ALIGN;
        let total = hlen + pad;
        let fits = if major == 1 {
            total <= u16::MAX as usize
        } else {
            total <= u32::MAX as usize
        };
        if !fits {
            continue;
        }
        let mut out = Vec::with_capacity(MAGIC.len() + 2 + prefix + total);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&[major, 0]);
        if major == 1 {
            out.extend_from_slice(&(total as u16).to_le_bytes());
        } else {
            out.extend_from_slice(&(total as u32).to_le_bytes());
        }
        out.extend_from_slice(dict.as_bytes());
        out.extend(std::iter::repeat_n(b' ', pad));
        out.push(b'\n');
        return Ok(out);
    }
    Err(Error::Value(format!(
        "npy header of {hlen} bytes is too long"
    )))
}

/// One array as `.npy` to `out`; `elem` says what the view's elements are.
pub fn write(out: &mut impl Write, view: &View, elem: &Elem) -> Result<()> {
    if view.item() != elem.size {
        return Err(Error::Value(format!(
            "{} elements are {} bytes, the view's are {}",
            elem.descr,
            elem.size,
            view.item()
        )));
    }
    let fortran = view.is_f_contiguous() && !view.is_c_contiguous();
    put(
        out,
        &header(&elem.descr, fortran, view.shape())?,
        "the npy header",
    )?;
    let data = if fortran {
        view.reversed()
    } else {
        view.clone()
    };
    match data.as_c_bytes() {
        Some(bytes) => put(out, bytes, "npy data"),
        None => data.stream(out, BUF, |_| ()).map_err(write_err("npy data")),
    }
}

#[cfg(test)]
#[path = "npy_writer_tests.rs"]
mod tests;
