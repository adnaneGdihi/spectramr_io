//! What a DICOM read selects and returns: basic indexing, the facade's geometry, and the parallel
//! decode of the picked slices into one buffer.
//!
//! Peak memory: output + per thread one file's pixel bytes (+ one decoded slice when the
//! selection is a part of each slice). Picked files decode on scoped threads (`scoped_par`,
//! fork-safe, `RAYON_NUM_THREADS` sized); each writes its own slab, so the bytes do not depend
//! on the thread count. The sample loop masks bits per element and has no SIMD variant.
//!
//! Equivalence: bitwise against `readers/dicom.py` (pydicom `pixel_array` + `apply_rescale`)
//! (native/tests/test_dicom_*.py). Differences from pydicom, each pinned:
//! - compressed transfer syntaxes raise naming the UID (`test_compressed_syntax_raises_naming_the_uid`);
//! - a bad index raises with the shared selector's message (`test_bad_selectors_raise`).

use super::dicom::{Error, Header, Kind, is_dicom_file, pixel_bytes, read_header, series_headers};
use super::dicom_pixels::{Sample, decode};
use super::dtype::DType;
use super::reader::{Attr, Attrs, Layout, Order, Reader, cast_mut, f64_array, shape_attr};
use super::scoped_par;
use super::select::{Ax, Dim, Form, Selector, gather, resolve};
use std::path::Path;

type Res<T> = Result<T, Error>;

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
        let picked: Vec<Header> = lead.indices().map(|i| all[i].clone()).collect();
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
    out_shape.extend(rest.iter().filter(|d| d.keep).map(|d| d.count));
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

/// Decode every picked file into its slab of `out` on scoped threads (fork-safe); errors name the file.
pub fn fill<T: Sample>(plan: &Plan, out: &mut [T]) -> Res<()> {
    let slab: usize = plan.rest.iter().map(|d| d.count).product();
    // Identity on every axis, not just full length: a reversed slice must go through `gather`.
    let whole = plan
        .rest
        .iter()
        .zip(plan.reference().shape())
        .all(|(d, n)| d.is_full(n));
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
    scoped_par::try_for_each_slab(out, slab, &plan.files, one)
}

fn dtype_str(Kind(size, signed): Kind, big: bool) -> String {
    let order = if big { '>' } else { '<' };
    format!("{order}{}{size}", if signed { 'i' } else { 'u' })
}

/// A DICOM file or a series directory ordered by InstanceNumber, as pydicom's `pixel_array`
/// after `apply_rescale` (float64 when any slice is rescaled), indexed by ints and slices.
impl Reader for Plan {
    const FORMAT: &'static str = "dicom";

    fn open(path: &Path, sel: &Selector) -> Res<Self> {
        if sel.form == Form::Bare {
            return Err(Error::Type(format!(
                "a DICOM selector is a tuple of ints and slices; got {}",
                sel.repr
            )));
        }
        plan(path, &sel.items)
    }

    fn layout(&self) -> Layout {
        let dtype = match self.out {
            OutKind::F64 => DType::F64,
            OutKind::Raw(Kind(1, false)) => DType::U8,
            OutKind::Raw(Kind(1, true)) => DType::I8,
            OutKind::Raw(Kind(2, false)) => DType::U16,
            OutKind::Raw(Kind(2, true)) => DType::I16,
            OutKind::Raw(Kind(_, false)) => DType::U32,
            OutKind::Raw(Kind(_, true)) => DType::I32,
        };
        Layout {
            dtype,
            shape: self.out_shape.clone(),
            order: Order::C,
        }
    }

    /// The facade's `RawRecord.attrs`; the reference dataset is the first picked file.
    fn attrs(&self) -> Res<Attrs> {
        let r = self.reference();
        let (slope, inter) = (r.slope.unwrap_or(1.0), r.inter.unwrap_or(0.0));
        let affine = self
            .affine
            .map(|a| f64_array(&[4, 4], a.into_iter().flatten()));
        let spacing = self
            .spacing
            .map(|(row, col, slice)| Attr::Tuple(vec![row.into(), col.into(), slice.into()]));
        Ok(vec![
            ("source_format".into(), "dicom".into()),
            ("shape_on_disk".into(), shape_attr(&self.shape_on_disk)),
            (
                "disk_dtype".into(),
                Attr::Dtype(dtype_str(r.kind(), r.big_endian())),
            ),
            ("affine".into(), affine.unwrap_or(Attr::None)),
            ("spacing".into(), spacing.unwrap_or(Attr::None)),
            ("scl_slope".into(), slope.into()),
            ("scl_inter".into(), inter.into()),
            (
                "scaling_applied".into(),
                ((slope, inter) != (1.0, 0.0)).into(),
            ),
            ("series_instance_uid".into(), r.series_uid.as_str().into()),
        ])
    }

    fn read_into(self, out: &mut [u8]) -> Res<()> {
        let n = self.out_shape.iter().product();
        match self.layout().dtype {
            DType::F64 => fill(&self, cast_mut::<f64>(out, n)?),
            DType::U8 => fill(&self, cast_mut::<u8>(out, n)?),
            DType::I8 => fill(&self, cast_mut::<i8>(out, n)?),
            DType::U16 => fill(&self, cast_mut::<u16>(out, n)?),
            DType::I16 => fill(&self, cast_mut::<i16>(out, n)?),
            DType::U32 => fill(&self, cast_mut::<u32>(out, n)?),
            _ => fill(&self, cast_mut::<i32>(out, n)?),
        }
    }
}

#[cfg(test)]
#[path = "dicom_tests.rs"]
mod tests;
