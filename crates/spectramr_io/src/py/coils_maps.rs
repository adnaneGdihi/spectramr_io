//! Bindings for the per-pixel coil maps: unit-RSS renormalisation, the SENSE combine and the
//! ESPIRiT estimate. Caller-owned outputs, the GIL released, inputs and outputs may not overlap.

use super::super::coils::combine::{
    SENSE_MIN_SUPPORT_FRAC, sense_adjoint_threads, sense_floor_threads, unit_coil_rss_threads,
};
use super::super::coils::espirit::{Espirit, Subspace, espirit_subspace_threads};
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::linalg::coil_shape;
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

fn unit_t<M: Elem + Element>(
    py: Python<'_>,
    maps: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: (usize, usize, usize),
    eps: f64,
    t: usize,
) -> PyResult<()> {
    let mr: PyReadonlyArrayDyn<'_, M> = maps.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, M> = out.extract()?;
    let (s, d) = (
        super::c_slice("maps", &mr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    let e = <M::R as Real>::from_f64(eps);
    py.detach(|| unit_coil_rss_threads(s, shape, e, d, t))
        .map_err(err)
}

/// `unit_coil_rss(maps, coil_dim=coil_axis, eps)` into `out`; complex or real maps.
#[pyfunction]
#[pyo3(signature = (maps, out, coil_axis=0, eps=1e-8, threads=None))]
fn unit_coil_rss_into(
    py: Python<'_>,
    maps: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    coil_axis: usize,
    eps: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, maps, out)?;
    let t = threads_of(threads)?;
    let sh = coil_shape(&shape_of(maps)?, coil_axis, true)?;
    match dtype_name("maps", maps)?.as_str() {
        "float32" => unit_t::<f32>(py, maps, out, sh, eps, t),
        "float64" => unit_t::<f64>(py, maps, out, sh, eps, t),
        "complex64" => unit_t::<Complex<f32>>(py, maps, out, sh, eps, t),
        "complex128" => unit_t::<Complex<f64>>(py, maps, out, sh, eps, t),
        other => Err(PyTypeError::new_err(format!(
            "maps must be float or complex, got {other}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn sense_t<T: Real + Element>(
    py: Python<'_>,
    img: &Bound<'_, PyAny>,
    maps: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: (usize, usize, usize),
    plane: (usize, usize, usize),
    frac: Option<f64>,
    t: usize,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let ir: PyReadonlyArrayDyn<'_, Complex<T>> = img.extract()?;
    let mr: PyReadonlyArrayDyn<'_, Complex<T>> = maps.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<T>> = out.extract()?;
    let (i, m) = (super::c_slice("img", &ir)?, super::c_slice("maps", &mr)?);
    let d = super::c_slice_mut("out", &mut ow)?;
    py.detach(|| match frac {
        Some(f) => sense_floor_threads(i, m, shape, plane, f, d, t),
        None => sense_adjoint_threads(i, m, shape, d, t),
    })
    .map_err(err)
}

/// SENSE combine of coil images and complex maps (same shape, coil axis `coil_axis`) into `out`
/// (that shape without the coil axis), over `coil_combine_sense`'s relative floor: each plane of
/// the last two axes is floored at `min_support_frac` of its peak `sum_c |S_c|^2`. With
/// `min_support_frac=None` it is the undivided adjoint `sum_c conj(S_c) x_c`.
#[pyfunction]
#[pyo3(signature = (img, maps, out, coil_axis=0, min_support_frac=Some(SENSE_MIN_SUPPORT_FRAC), threads=None))]
fn sense_combine_into(
    py: Python<'_>,
    img: &Bound<'_, PyAny>,
    maps: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    coil_axis: usize,
    min_support_frac: Option<f64>,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, img, out)?;
    no_overlap(py, maps, out)?;
    let t = threads_of(threads)?;
    let full = shape_of(img)?;
    let sh = coil_shape(&full, coil_axis, true)?;
    let tail = &full[(coil_axis + 1).min(full.len())..];
    let hw: usize = tail.iter().rev().take(2).product();
    let plane = (sh.2 / hw.max(1), hw, 1);
    let f = min_support_frac;
    match dtype_name("img", img)?.as_str() {
        "complex64" => sense_t::<f32>(py, img, maps, out, sh, plane, f, t),
        "complex128" => sense_t::<f64>(py, img, maps, out, sh, plane, f, t),
        other => Err(PyTypeError::new_err(format!(
            "img must be complex, got {other}"
        ))),
    }
}

type SubViews<'py> = (
    PyReadwriteArrayDyn<'py, Complex<f32>>,
    PyReadwriteArrayDyn<'py, f32>,
    PyReadwriteArrayDyn<'py, f32>,
);

/// `estimate_csm_espirit(kspace, C, ...)` for complex64 `kspace` `(B, C, H, W)` (DC at the centre)
/// into `maps` of that shape; the ACS window is `rows = (start, stop)`, `cols = (start, stop)` as
/// `espirit_acs_window` returns it. `subspace`, when given, is `(null_projector (B, H, W, C, C)
/// complex64, leading (B, H, W), second (B, H, W) float32)`, filled alongside the maps. Returns the
/// number of kept singular vectors per item.
#[pyfunction]
#[pyo3(signature = (kspace, maps, rows, cols, kernel_size=6, sigma_threshold=0.02, eigen_threshold=0.95, phase_ref_coil=0, max_n_keep=None, threads=None, subspace=None))]
#[allow(clippy::too_many_arguments)]
fn espirit_maps_into(
    py: Python<'_>,
    kspace: &Bound<'_, PyAny>,
    maps: &Bound<'_, PyAny>,
    rows: (usize, usize),
    cols: (usize, usize),
    kernel_size: usize,
    sigma_threshold: f64,
    eigen_threshold: f64,
    phase_ref_coil: usize,
    max_n_keep: Option<usize>,
    threads: Option<usize>,
    subspace: Option<(Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>)>,
) -> PyResult<Vec<usize>> {
    no_overlap(py, kspace, maps)?;
    let kr: PyReadonlyArrayDyn<'_, Complex<f32>> = kspace.extract()?;
    let mut mw: PyReadwriteArrayDyn<'_, Complex<f32>> = maps.extract()?;
    let shape = kr.shape().to_vec();
    if shape.len() != 4 || mw.shape() != shape.as_slice() {
        return Err(PyValueError::new_err(format!(
            "kspace and maps must be one complex64 (B, C, H, W) shape, got {shape:?} and {:?}",
            mw.shape()
        )));
    }
    let t = threads_of(threads)?;
    let (c, h, w) = (shape[1], shape[2], shape[3]);
    let e = Espirit {
        kernel_size,
        sigma_threshold,
        eigen_threshold,
        phase_ref_coil,
        max_n_keep,
    };
    let (k, m) = (
        super::c_slice("kspace", &kr)?,
        super::c_slice_mut("maps", &mut mw)?,
    );
    let mut held: Option<SubViews<'_>> = match &subspace {
        None => None,
        Some((n, l, s)) => {
            for out in [n, l, s] {
                no_overlap(py, kspace, out)?;
                no_overlap(py, maps, out)?;
            }
            Some((n.extract()?, l.extract()?, s.extract()?))
        }
    };
    let b = shape[0];
    let mut subs: Vec<Option<Subspace<'_>>> = match held.as_mut() {
        None => (0..b).map(|_| None).collect(),
        Some((n, l, s)) => {
            if n.shape() != [b, h, w, c, c] || l.shape() != [b, h, w] || s.shape() != [b, h, w] {
                return Err(PyValueError::new_err(format!(
                    "subspace outputs must be ({b}, {h}, {w}, {c}, {c}), ({b}, {h}, {w}) twice"
                )));
            }
            super::c_slice_mut("null_projector", n)?
                .chunks_exact_mut(h * w * c * c)
                .zip(super::c_slice_mut("leading", l)?.chunks_exact_mut(h * w))
                .zip(super::c_slice_mut("second", s)?.chunks_exact_mut(h * w))
                .map(|((null_projector, leading), second)| {
                    Some(Subspace {
                        null_projector,
                        leading,
                        second,
                    })
                })
                .collect()
        }
    };
    py.detach(|| {
        k.chunks_exact(c * h * w)
            .zip(m.chunks_exact_mut(c * h * w))
            .zip(subs.drain(..))
            .map(|((ki, mi), sub)| {
                let (r, q) = (rows.0..rows.1, cols.0..cols.1);
                espirit_subspace_threads(ki, (c, h, w), r, q, &e, mi, sub, t)
            })
            .collect::<Result<Vec<_>, _>>()
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unit_coil_rss_into, m)?)?;
    m.add_function(wrap_pyfunction!(sense_combine_into, m)?)?;
    m.add_function(wrap_pyfunction!(espirit_maps_into, m)?)
}
