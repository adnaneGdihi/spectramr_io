//! A selection whose innermost runs are single short elements (a flip or a step on the fastest
//! axis), described as covering lines: each line is read as one unit-step run and its elements
//! are copied out by one typed strided loop (`strided::copy_run`) instead of one call per element.

use super::select::Dim;
use super::strided::copy_run;

/// Widest element, in bytes, that `copy_run` copies with one load and store.
const TYPED: usize = 16;

pub struct Lines {
    /// The selection with its innermost axis widened to the covering unit-step range.
    pub shape: Vec<usize>,
    pub dims: Vec<Dim>,
    /// Bytes of one element of `shape`.
    pub item: usize,
    /// Elements one line covers, and the bytes its selected ones fill.
    pub span: usize,
    pub put: usize,
    /// Byte offset in the line of the first selected element, and the step to the next.
    first: isize,
    step: isize,
}

impl Lines {
    /// `None` when the innermost runs are not strided single elements, or a line covers more than
    /// `max_span` bytes or leaves more than `max_gap` unselected bytes between two elements.
    pub fn of(
        shape: &[usize],
        dims: &[Dim],
        size: usize,
        max_span: usize,
        max_gap: usize,
    ) -> Option<Lines> {
        let k = dims.iter().zip(shape).rposition(|(d, &n)| !d.is_full(n))?;
        let item = shape[k + 1..].iter().product::<usize>() * size;
        let d = dims[k];
        if d.is_unit() || item == 0 || item > TYPED {
            return None;
        }
        let (a, b) = (d.at(0), d.at(d.count - 1));
        let (lo, span) = (a.min(b), a.abs_diff(b) + 1);
        if span * item > max_span || (d.step.unsigned_abs() - 1) * item > max_gap {
            return None;
        }
        let mut dims = dims[..=k].to_vec();
        dims[k] = Dim {
            start: lo,
            step: 1,
            count: span,
            keep: true,
        };
        Some(Lines {
            shape: shape[..=k].to_vec(),
            dims,
            item,
            span,
            put: d.count * item,
            first: ((a - lo) * item) as isize,
            step: d.step * item as isize,
        })
    }

    /// The selected elements of one covering line, in output order.
    pub fn copy(&self, line: &[u8], out: &mut [u8]) {
        copy_run(line, self.first, self.step, self.item, out);
    }
}
