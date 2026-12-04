//! The one selector every reader takes: a NumPy basic index plus an optional member key, its
//! resolution against a shape (CPython slice semantics), and the strided copy of a selection.

use super::error::{Error, Result};

/// One basic-index entry as the caller passed it. `Bad` keeps the repr of anything that is not
/// an int, a slice or Ellipsis (bools included), so each format rejects it with its own error.
#[derive(Clone, Debug, PartialEq)]
pub enum Ax {
    Int(i64),
    Slice(Option<i64>, Option<i64>, Option<i64>),
    Ellipsis,
    Bad(String),
}

/// How the index was given: absent, as a tuple, or as one bare item (`read(p, 3)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    None,
    Tuple,
    Bare,
}

#[derive(Clone, Debug)]
pub struct Selector {
    pub items: Vec<Ax>,
    pub form: Form,
    /// The caller's spelling, for error messages.
    pub repr: String,
    /// A container member (HDF5 dataset, npz array); `None` means "the only one".
    pub key: Option<String>,
}

impl Selector {
    pub fn all() -> Self {
        Selector {
            items: Vec::new(),
            form: Form::None,
            repr: "None".into(),
            key: None,
        }
    }
}

/// The indices one axis keeps: `start + p * step` for `p < count`. `keep` is false for an
/// integer index, whose axis is dropped from the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim {
    pub start: usize,
    pub step: isize,
    pub count: usize,
    pub keep: bool,
}

impl Dim {
    pub fn full(len: usize) -> Self {
        Dim {
            start: 0,
            step: 1,
            count: len,
            keep: true,
        }
    }

    pub fn at(&self, p: usize) -> usize {
        (self.start as isize + p as isize * self.step) as usize
    }

    pub fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.count).map(|p| self.at(p))
    }

    /// Consecutive ascending indices (any step over at most one index).
    pub fn is_unit(&self) -> bool {
        self.count <= 1 || self.step == 1
    }

    /// The whole axis, in order.
    pub fn is_full(&self, len: usize) -> bool {
        self.keep && self.count == len && (len == 0 || (self.start == 0 && self.is_unit()))
    }
}

/// CPython's `slice(start, stop, step).indices(len)` and the length of the range it makes.
pub fn slice(len: usize, start: Option<i64>, stop: Option<i64>, step: Option<i64>) -> Result<Dim> {
    let step = i128::from(step.unwrap_or(1));
    if step == 0 {
        return Err(Error::Value("slice step cannot be zero".into()));
    }
    let n = len as i128;
    let (lower, upper) = if step < 0 { (-1, n - 1) } else { (0, n) };
    let clamp = |v: i64| {
        let v = i128::from(v);
        if v < 0 {
            (v + n).max(lower)
        } else {
            v.min(upper)
        }
    };
    let lo = start.map_or(if step < 0 { upper } else { lower }, clamp);
    let hi = stop.map_or(if step < 0 { lower } else { upper }, clamp);
    let count = match step > 0 {
        true if lo < hi => (hi - lo - 1) / step + 1,
        false if hi < lo => (lo - hi - 1) / -step + 1,
        _ => 0,
    };
    Ok(Dim {
        start: if count == 0 { 0 } else { lo as usize },
        step: step.clamp(-(isize::MAX as i128), isize::MAX as i128) as isize,
        count: count as usize,
        keep: true,
    })
}

/// NumPy basic indexing (ints, slices, one Ellipsis) of an array of `shape`, axis by axis.
pub fn resolve(items: &[Ax], shape: &[usize]) -> Result<Vec<Dim>> {
    let ellipses = items.iter().filter(|a| matches!(a, Ax::Ellipsis)).count();
    if ellipses > 1 {
        return Err(Error::Index(
            "an index can only have a single ellipsis".into(),
        ));
    }
    let given = items.len() - ellipses;
    if given > shape.len() {
        return Err(Error::Index(format!(
            "too many indices: {given} for {} axes",
            shape.len()
        )));
    }
    let mut dims = Vec::with_capacity(shape.len());
    for ax in items {
        let k = dims.len();
        match ax {
            Ax::Ellipsis => dims.extend(
                shape[k..k + shape.len() - given]
                    .iter()
                    .map(|&n| Dim::full(n)),
            ),
            &Ax::Int(i) => {
                let n = shape[k];
                let at = if i < 0 { i + n as i64 } else { i };
                if at < 0 || at >= n as i64 {
                    return Err(Error::Index(format!(
                        "index {i} is outside [-{n}, {n}) on axis {k} ({n} entries)"
                    )));
                }
                dims.push(Dim {
                    start: at as usize,
                    step: 1,
                    count: 1,
                    keep: false,
                });
            }
            &Ax::Slice(a, b, c) => dims.push(slice(shape[k], a, b, c)?),
            Ax::Bad(repr) => {
                return Err(Error::Type(format!(
                    "axis {k}: index must be an int or a slice, got {repr}"
                )));
            }
        }
    }
    while dims.len() < shape.len() {
        dims.push(Dim::full(shape[dims.len()]));
    }
    Ok(dims)
}

/// The output shape of a resolved selection.
pub fn out_shape(dims: &[Dim]) -> Vec<usize> {
    dims.iter().filter(|d| d.keep).map(|d| d.count).collect()
}

/// The run layout of a selection: the outer axes that index runs (`outer`), the run length in
/// elements (`len`), the element offset of the first run (`base`) and the C strides.
struct Plan {
    strides: Vec<usize>,
    outer: usize,
    len: usize,
    base: usize,
}

/// `None` when the selection is empty. Axes from the first whole tail on are one run, and the
/// axis before them joins it when unit-step.
fn plan(shape: &[usize], dims: &[Dim]) -> Option<Plan> {
    let mut strides = vec![1usize; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * shape[k + 1];
    }
    let mut tail = dims.len();
    while tail > 0 && dims[tail - 1].is_full(shape[tail - 1]) {
        tail -= 1;
    }
    let tail_len: usize = shape[tail..].iter().product();
    let (outer, len) = match tail.checked_sub(1) {
        Some(k) if dims[k].is_unit() => (k, dims[k].count * tail_len),
        _ => (tail, tail_len),
    };
    let base = dims
        .get(outer)
        .filter(|_| outer < tail)
        .map_or(0, |d| d.start * strides[outer]);
    if len == 0 || dims[..outer].iter().any(|d| d.count == 0) {
        return None;
    }
    Some(Plan {
        strides,
        outer,
        len,
        base,
    })
}

/// Calls `run(src, len)` for each contiguous run of the selection of a C-ordered array of
/// `shape`, in output order, with element offsets. A whole array is one run, so a file read
/// of it is one `pread`.
pub fn for_each_run<E>(
    shape: &[usize],
    dims: &[Dim],
    mut run: impl FnMut(usize, usize) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    let Some(p) = plan(shape, dims) else {
        return Ok(());
    };
    let mut pos = vec![0usize; p.outer];
    loop {
        let off: usize = (0..p.outer)
            .map(|k| dims[k].at(pos[k]) * p.strides[k])
            .sum();
        run(p.base + off, p.len)?;
        let Some(k) = (0..p.outer).rev().find(|&k| pos[k] + 1 < dims[k].count) else {
            return Ok(());
        };
        pos[k] += 1;
        pos[k + 1..].iter_mut().for_each(|x| *x = 0);
    }
}

/// Calls `run(src, dst, len)` for the same runs as `for_each_run`, but in ascending order of
/// `src`, with `dst` the run's element offset in the output. The order is a mixed-radix walk over
/// the outer axes' stored indices, so the state is one counter per axis: a selection whose runs
/// leave storage order costs no run table, whatever its length.
pub fn for_each_run_sorted<E>(
    shape: &[usize],
    dims: &[Dim],
    mut run: impl FnMut(usize, usize, usize) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    let Some(p) = plan(shape, dims) else {
        return Ok(());
    };
    let mut q = vec![0usize; p.outer];
    loop {
        let (mut src, mut dst) = (p.base, 0);
        for k in 0..p.outer {
            let pos = if dims[k].step > 0 {
                q[k]
            } else {
                dims[k].count - 1 - q[k]
            };
            src += dims[k].at(pos) * p.strides[k];
            dst = dst * dims[k].count + pos;
        }
        run(src, dst * p.len, p.len)?;
        let Some(k) = (0..p.outer).rev().find(|&k| q[k] + 1 < dims[k].count) else {
            return Ok(());
        };
        q[k] += 1;
        q[k + 1..].iter_mut().for_each(|x| *x = 0);
    }
}

/// Copy the `dims` selection of `src` (C order, `shape`) into `dst`.
pub fn gather<T: Copy>(src: &[T], shape: &[usize], dims: &[Dim], dst: &mut [T]) {
    let mut at = 0;
    let _ = for_each_run::<()>(shape, dims, |s, n| {
        dst[at..at + n].copy_from_slice(&src[s..s + n]);
        at += n;
        Ok(())
    });
}

#[cfg(test)]
#[path = "select_tests.rs"]
mod tests;
