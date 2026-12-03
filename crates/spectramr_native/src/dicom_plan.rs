//! What a DICOM read selects and returns: basic indexing, the facade's geometry, and the parallel
//! decode of the picked slices into one buffer.

use super::dicom::{
    Ax, Error, Header, Kind, is_dicom_file, pixel_bytes, read_header, series_headers,
};
use super::dicom_pixels::{Sample, decode, gather};
use rayon::prelude::*;
use std::path::Path;

type Res<T> = Result<T, Error>;

/// The indices one axis keeps; `keep` is false for an integer index (the axis is dropped).
#[derive(Clone, Debug, PartialEq)]
pub struct Dim {
    pub idx: Vec<usize>,
    pub keep: bool,
}

impl Dim {
    fn full(len: usize) -> Self {
        Dim {
            idx: (0..len).collect(),
            keep: true,
        }
    }
}

/// CPython's `slice.indices(len)` followed by `range(...)`.
fn slice_indices(
    len: usize,
    start: Option<isize>,
    stop: Option<isize>,
    step: Option<isize>,
) -> Res<Vec<usize>> {
    let (n, step) = (len as isize, step.unwrap_or(1));
    if step == 0 {
        return Err(Error::Value("slice step cannot be zero".into()));
    }
    let clamp = |v: isize| match v {
        v if v < 0 && v + n < 0 => {
            if step < 0 {
                -1
            } else {
                0
            }
        }
        v if v < 0 => v + n,
        v if v >= n => {
            if step < 0 {
                n - 1
            } else {
                n
            }
        }
        v => v,
    };
    let lo = start.map_or(if step < 0 { n - 1 } else { 0 }, clamp);
    let hi = stop.map_or(if step < 0 { -1 } else { n }, clamp);
    let mut out = Vec::new();
    let mut i = lo;
    while (step > 0 && i < hi) || (step < 0 && i > hi) {
        out.push(i as usize);
        i += step;
    }
    Ok(out)
}

/// NumPy basic indexing (ints, slices, one Ellipsis) of an array of `shape`, axis by axis.
pub fn resolve(index: &[Ax], shape: &[usize]) -> Res<Vec<Dim>> {
    let ellipses = index.iter().filter(|a| matches!(a, Ax::Ellipsis)).count();
    if ellipses > 1 {
        return Err(Error::Index(
            "an index can only have a single ellipsis ('...')".into(),
        ));
    }
    let given = index.len() - ellipses;
    if given > shape.len() {
        return Err(Error::Index(format!(
            "too many indices for array: array is {}-dimensional, but {given} were indexed",
            shape.len()
        )));
    }
    let mut dims = Vec::with_capacity(shape.len());
    for ax in index {
        let len = shape[dims.len()];
        match *ax {
            Ax::Ellipsis => {
                let at = dims.len();
                dims.extend(
                    shape[at..at + shape.len() - given]
                        .iter()
                        .map(|&n| Dim::full(n)),
                );
            }
            Ax::Int(i) => {
                let j = if i < 0 { i + len as isize } else { i };
                if j < 0 || j >= len as isize {
                    return Err(Error::Index(format!(
                        "index {i} is out of bounds for axis {} with size {len}",
                        dims.len()
                    )));
                }
                dims.push(Dim {
                    idx: vec![j as usize],
                    keep: false,
                });
            }
            Ax::Slice(a, b, c) => dims.push(Dim {
                idx: slice_indices(len, a, b, c)?,
                keep: true,
            }),
        }
    }
    while dims.len() < shape.len() {
        dims.push(Dim::full(shape[dims.len()]));
    }
    Ok(dims)
}

/// `spacing` holds (row, column, slice); the slice entry is None when no slice spacing is known.
pub type Spacing = (f64, f64, Option<f64>);

/// `readers/dicom.py::_geometry`: LPS affine in (row, column, slice) index order, nothing defaulted.
pub fn geometry(
    h: &Header,
    slice_spacing: Option<f64>,
) -> (Option<[[f64; 4]; 4]>, Option<Spacing>) {
    let (Some(iop), Some(ipp), Some(ps)) = (&h.iop, &h.ipp, &h.pixel_spacing) else {
        return (None, None);
    };
    let (r, c, d_row, d_col) = (&iop[0..3], &iop[3..6], ps[0], ps[1]);
    let Some(d_slice) = slice_spacing.or(h.thickness) else {
        return (None, Some((d_row, d_col, None)));
    };
    // np.cross: a1*b2 - a2*b1 and so on, each product rounded separately.
    let n = [
        r[1] * c[2] - r[2] * c[1],
        r[2] * c[0] - r[0] * c[2],
        r[0] * c[1] - r[1] * c[0],
    ];
    let mut a = [[0.0; 4]; 4];
    for k in 0..3 {
        a[k] = [c[k] * d_row, r[k] * d_col, n[k] * d_slice, ipp[k]];
    }
    a[3][3] = 1.0;
    (Some(a), Some((d_row, d_col, Some(d_slice))))
}

/// `np.linalg.norm(p1 - p0)`; numpy's BLAS ddot accumulates with FMA, so this does too.
fn distance(p0: &[f64], p1: &[f64]) -> f64 {
    let d: Vec<f64> = p1.iter().zip(p0).map(|(b, a)| b - a).collect();
    d[2].mul_add(d[2], d[1].mul_add(d[1], d[0] * d[0])).sqrt()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutKind {
    Raw(Kind),
    F64,
}

pub struct Plan {
    pub files: Vec<Header>,
    pub rest: Vec<Dim>,
    pub out_shape: Vec<usize>,
    pub out: OutKind,
    pub affine: Option<[[f64; 4]; 4]>,
    pub spacing: Option<Spacing>,
    pub shape_on_disk: Vec<usize>,
}

impl Plan {
    /// The facade's reference dataset: the first picked file.
    pub fn reference(&self) -> &Header {
        &self.files[0]
    }
}

/// Read headers, pick files, and fix the output shape and dtype; decodes no pixel data.
pub fn plan(path: &Path, index: &[Ax]) -> Res<Plan> {
    let (files, lead_keep, rest, spacing, on_disk) = if path.is_dir() {
        if index.iter().any(|a| matches!(a, Ax::Ellipsis)) {
            return Err(Error::Value(
                "a DICOM series selector indexes (slice, row, col) explicitly; no Ellipsis".into(),
            ));
        }
        let all = series_headers(path)?;
        let lead = resolve(&index[..index.len().min(1)], &[all.len()])?.remove(0);
        let picked: Vec<Header> = lead.idx.iter().map(|&i| all[i].clone()).collect();
        let Some(first) = picked.first() else {
            return Err(Error::Value(format!(
                "{}: the selector picks no slice",
                path.display()
            )));
        };
        for h in &picked[1..] {
            if h.shape() != first.shape() || h.kind() != first.kind() {
                return Err(Error::Value(format!(
                    "{}: shape {:?}/{:?} differs from {} ({:?}/{:?}); cannot stack the series",
                    h.path.display(),
                    h.shape(),
                    h.kind(),
                    first.path.display(),
                    first.shape(),
                    first.kind()
                )));
            }
        }
        let rest = resolve(&index[index.len().min(1)..], &first.shape())?;
        let gap = match (
            &all.first().and_then(|h| h.ipp.clone()),
            all.get(1).and_then(|h| h.ipp.clone()),
        ) {
            (Some(p0), Some(p1)) => Some(distance(p0, &p1)),
            _ => None,
        };
        let on_disk = vec![all.len(), first.rows, first.cols];
        (picked, lead.keep, rest, gap, on_disk)
    } else {
        if !is_dicom_file(path) {
            return Err(Error::Value(format!(
                "{} is not a DICOM Part 10 file",
                path.display()
            )));
        }
        let h = read_header(path)?;
        let rest = resolve(index, &h.shape())?;
        let on_disk = h.shape();
        (vec![h], false, rest, None, on_disk)
    };
    let mut out_shape = if lead_keep { vec![files.len()] } else { vec![] };
    out_shape.extend(rest.iter().filter(|d| d.keep).map(|d| d.idx.len()));
    let rescaled = files.iter().any(|h| h.rescale().is_some());
    let out = if rescaled {
        OutKind::F64
    } else {
        OutKind::Raw(files[0].kind())
    };
    let (affine, spacing) = geometry(&files[0], spacing);
    Ok(Plan {
        files,
        rest,
        out_shape,
        out,
        affine,
        spacing,
        shape_on_disk: on_disk,
    })
}

/// Decode every picked file into its slab of `out` in parallel; errors name the file.
pub fn fill<T: Sample>(plan: &Plan, out: &mut [T]) -> Res<()> {
    let slab: usize = plan.rest.iter().map(|d| d.idx.len()).product();
    // Identity on every axis, not just full length: a reversed slice must go through `gather`.
    let whole = plan
        .rest
        .iter()
        .zip(plan.reference().shape())
        .all(|(d, n)| d.keep && d.idx.len() == n && d.idx.iter().enumerate().all(|(k, &i)| k == i));
    let one = |h: &Header, dst: &mut [T]| -> Res<()> {
        let bytes = pixel_bytes(h)?;
        if whole {
            decode(h, &bytes, dst);
        } else {
            let mut full = vec![T::default(); h.shape().iter().product()];
            decode(h, &bytes, &mut full);
            gather(&full, &h.shape(), &plan.rest, dst);
        }
        Ok(())
    };
    if slab == 0 {
        return plan.files.par_iter().try_for_each(|h| one(h, &mut []));
    }
    out.par_chunks_mut(slab)
        .zip(plan.files.par_iter())
        .try_for_each(|(dst, h)| one(h, dst))
}

#[cfg(test)]
#[path = "dicom_tests.rs"]
mod tests;
