//! NumPy basic indexing of a NIfTI volume, as nibabel's `dataobj[sel]`: ints (negative counts from
//! the end, an int axis is dropped), slices (any step, negative bounds) and `Ellipsis` anywhere.
//! A selection that is one run of the file's Fortran-ordered elements stays a single byte-range
//! read; any other is read as the byte range that covers it and gathered run by run.
//! Anything else (`None`, arrays, bools, floats) raises.

use super::error::{Error, Result};
use super::select::{Ax, Dim, Form, Selector, for_each_run, out_shape, resolve};
use super::shape::count;
use super::volume_select::{Select, select};

/// A selection as the NIfTI reader takes it: the shared `All`/`Last` forms, or a general index.
#[derive(Clone, Debug, PartialEq)]
pub enum Pick {
    Plain(Select),
    Index(Vec<Ax>),
}

impl From<Select> for Pick {
    fn from(s: Select) -> Self {
        Pick::Plain(s)
    }
}

impl From<&Pick> for Pick {
    fn from(p: &Pick) -> Self {
        p.clone()
    }
}

impl Pick {
    /// The whole array, which is read once and streamed when it is gzipped.
    pub fn is_all(&self) -> bool {
        *self == Pick::Plain(Select::All)
    }

    pub fn from_selector(sel: &Selector) -> Result<Pick> {
        if sel.items.iter().any(|a| matches!(a, Ax::Bad(_))) {
            return Err(Error::Value(format!(
                "selector must be None, an int, a slice, Ellipsis or a tuple of those; got {}",
                sel.repr
            )));
        }
        Ok(match (sel.form, sel.items.as_slice()) {
            (Form::None, _) | (Form::Tuple, []) => Pick::Plain(Select::All),
            (Form::Tuple, [Ax::Ellipsis, Ax::Int(k)]) => Pick::Plain(Select::Last(*k)),
            (_, items) => Pick::Index(items.to_vec()),
        })
    }
}

/// The selected voxels of a volume with `dims` (file axis order, first axis fastest).
pub struct Picked {
    /// Shape of the result: the kept axes, in file order.
    pub out_shape: Vec<usize>,
    /// Number of selected elements.
    pub n: usize,
    /// The element range `start..start + len` read from the file; `len == n` without a gather.
    pub start: usize,
    pub len: usize,
    pub gather: Option<Gather>,
}

/// Copies the selected runs out of the covering range. The file is a C array of the reversed
/// axes, so the selection is resolved on those and the output comes out in Fortran order.
#[derive(Clone, Debug)]
pub struct Gather {
    shape_c: Vec<usize>,
    dims_c: Vec<Dim>,
    start: usize,
}

impl Gather {
    /// `cover` holds the elements from `start` of `size` bytes; `out` gets the selection in order.
    pub fn copy(&self, cover: &[u8], size: usize, out: &mut [u8]) {
        let mut at = 0;
        let _ = for_each_run::<()>(&self.shape_c, &self.dims_c, |s, n| {
            let from = (s - self.start) * size;
            out[at..at + n * size].copy_from_slice(&cover[from..from + n * size]);
            at += n * size;
            Ok(())
        });
    }
}

pub fn pick(dims: &[usize], sel: &Pick) -> Result<Picked> {
    match sel {
        Pick::Plain(s) => {
            let (start, n, out_shape) = select(dims, *s)?;
            Ok(Picked {
                out_shape,
                n,
                start,
                len: n,
                gather: None,
            })
        }
        Pick::Index(items) => index(dims, items),
    }
}

fn index(dims: &[usize], items: &[Ax]) -> Result<Picked> {
    let total = count(dims).ok_or_else(|| Error::Value(format!("shape {dims:?} overflows")))?;
    let axes = resolve(items, dims)?;
    let shape = out_shape(&axes);
    let n: usize = axes.iter().map(|d| d.count).product();
    let shape_c: Vec<usize> = dims.iter().rev().copied().collect();
    let dims_c: Vec<Dim> = axes.iter().rev().copied().collect();
    let empty = Picked {
        out_shape: shape,
        n,
        start: 0,
        len: 0,
        gather: None,
    };
    if n == 0 || total == 0 {
        return Ok(empty);
    }
    let (mut runs, mut first) = (0, (0, 0));
    let _ = for_each_run(&shape_c, &dims_c, |s, l| {
        runs += 1;
        first = (s, l);
        if runs == 1 { Ok(()) } else { Err(()) }
    });
    if runs == 1 {
        return Ok(Picked {
            start: first.0,
            len: first.1,
            ..empty
        });
    }
    // The covering range runs from the lowest to the highest selected element.
    let mut stride = 1usize;
    let (mut lo, mut hi) = (0usize, 0usize);
    for (d, &len) in dims_c.iter().zip(&shape_c).rev() {
        let (a, b) = (d.at(0), d.at(d.count - 1));
        (lo, hi) = (lo + a.min(b) * stride, hi + a.max(b) * stride);
        stride *= len;
    }
    let gather = Gather {
        shape_c,
        dims_c,
        start: lo,
    };
    Ok(Picked {
        start: lo,
        len: hi + 1 - lo,
        gather: Some(gather),
        ..empty
    })
}

#[cfg(test)]
#[path = "volume_gather_tests.rs"]
mod tests;
