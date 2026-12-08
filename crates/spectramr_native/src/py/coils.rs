//! Python bindings of `coils/`: keep sets, coil zeroing and SVD coil compression (maps and
//! ESPIRiT: `coils_maps.rs`). Arrays are C-contiguous; outputs are the caller's, refused when they
//! overlap an input; the GIL is released around each kernel. Coil axis as each function states.

use super::super::coils::apply::{CoilElem, ZeroRule, mask_covariance, zero_coils_threads};
use super::super::coils::compress::{Solver, apply_bases_threads, fit_bases_threads};
use super::super::coils::dropout;
use super::super::kernels::linalg::{Planes, PlanesMut};
use super::super::kernels::math::Real;
use super::super::rng::Stream;
use super::linalg::{coil_kind, coil_shape, planes_mut_of, planes_of};
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// `CoilDropout`'s keep set into `out` (`(C,)` bool); returns whether it fired. `draws` =
/// `(fired, count, perm)` reproduces the owner's draws; without it sample `index` of `seed`.
#[pyfunction]
#[pyo3(signature = (out, probability, min_coils=2, seed=0, index=0, draws=None))]
fn coil_dropout_keep_into(
    mut out: PyReadwriteArrayDyn<'_, bool>,
    probability: f64,
    min_coils: usize,
    seed: u64,
    index: u64,
    draws: Option<(bool, usize, Vec<usize>)>,
) -> PyResult<bool> {
    let keep = super::c_slice_mut("out", &mut out)?;
    dropout::check_dropout(probability, min_coils).map_err(err)?;
    match draws {
        Some((fired, count, perm)) => {
            dropout::dropout_keep_from(min_coils, fired, count, &perm, keep).map_err(err)?;
            Ok(fired)
        }
        None => dropout::dropout_keep_stream(
            &Stream::from_owner_seed(seed),
            index,
            probability,
            min_coils,
            keep,
        )
        .map_err(err),
    }
}

/// `CoilSubset`'s keep set of the fixed `indices` into `out` (`(C,)` bool).
#[pyfunction]
fn coil_subset_keep_into(
    mut out: PyReadwriteArrayDyn<'_, bool>,
    indices: Vec<usize>,
) -> PyResult<()> {
    dropout::subset_keep(&indices, super::c_slice_mut("out", &mut out)?).map_err(err)
}

/// D50's dead coils into `out` (`(C,)` bool) and the first dead line (of `lines`), returned.
/// `u` (`C + 1` float32) reproduces the owner's uniforms; without it sample `index` of `seed`.
#[pyfunction]
#[pyo3(signature = (out, theta, max_fraction=0.5, lines=1, seed=0, index=0, u=None))]
#[allow(clippy::too_many_arguments)]
fn d50_dead_into(
    mut out: PyReadwriteArrayDyn<'_, bool>,
    theta: f64,
    max_fraction: f64,
    lines: usize,
    seed: u64,
    index: u64,
    u: Option<Vec<f32>>,
) -> PyResult<usize> {
    let dead = super::c_slice_mut("out", &mut out)?;
    let n = dropout::d50_n_drop(theta, max_fraction, dead.len()).map_err(err)?;
    match u {
        Some(u) => dropout::d50_dead_from(&u, n, lines, dead),
        None => dropout::d50_dead_stream(&Stream::from_owner_seed(seed), index, n, lines, dead),
    }
    .map_err(err)
}

fn rule_of(name: &str) -> PyResult<ZeroRule> {
    match name {
        "multiply" => Ok(ZeroRule::Multiply),
        "select" => Ok(ZeroRule::Select),
        _ => Err(PyValueError::new_err(format!(
            "rule {name:?} is not 'multiply' or 'select'"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn zero_t<E: CoilElem + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: (usize, usize, usize),
    per: usize,
    drop: &[bool],
    region: Option<&[u8]>,
    rule: ZeroRule,
    t: usize,
) -> PyResult<()> {
    let xr: PyReadonlyArrayDyn<'_, E> = x.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, E> = out.extract()?;
    let (s, d) = (
        super::c_slice("x", &xr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    py.detach(|| zero_coils_threads(Some(s), shape, per, drop, region, rule, d, t))
        .map_err(err)
}

/// `x` with the coils `drop` marks zeroed, into `out`. `drop` `(C,)` puts the coil axis at 0 of a
/// sample; `(B, C)` at 1 of a batch. `per_coil` channels per coil (2: interleaved real). `region`
/// (`post` or `B * post` elements, non-zero inside) limits the zeroing. `rule`: "multiply"
/// (`CoilSubset` / `CoilDropout`) or "select" (D50).
#[pyfunction]
#[pyo3(signature = (x, out, drop, per_coil=1, region=None, rule="multiply", threads=None))]
#[allow(clippy::too_many_arguments)]
fn zero_coils_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    drop: PyReadonlyArrayDyn<'_, bool>,
    per_coil: usize,
    region: Option<PyReadonlyArrayDyn<'_, u8>>,
    rule: &str,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    let shape = shape_of(x)?;
    let axis = drop.shape().len() - 1;
    let ch = *shape
        .get(axis)
        .ok_or_else(|| PyValueError::new_err("x has too few dims"))?;
    let pre: usize = shape[..axis].iter().product();
    let post: usize = shape[axis + 1..].iter().product();
    let coils = ch / per_coil.max(1);
    let dr = super::c_slice("drop", &drop)?;
    let rg = region
        .as_ref()
        .map(|r| super::c_slice("region", r))
        .transpose()?;
    let (sh, rule) = ((pre, coils, post), rule_of(rule)?);
    match dtype_name("x", x)?.as_str() {
        "float32" => zero_t::<f32>(py, x, out, sh, per_coil, dr, rg, rule, t),
        "float64" => zero_t::<f64>(py, x, out, sh, per_coil, dr, rg, rule, t),
        "complex64" => zero_t::<Complex<f32>>(py, x, out, sh, per_coil, dr, rg, rule, t),
        "complex128" => zero_t::<Complex<f64>>(py, x, out, sh, per_coil, dr, rg, rule, t),
        other => Err(PyTypeError::new_err(format!(
            "zero_coils_into does not accept {other}"
        ))),
    }
}

/// `cov * (keep[:, None] & keep[None, :])` into `out` (complex64 or complex128 `(C, C)`).
#[pyfunction]
fn mask_covariance_into(
    py: Python<'_>,
    cov: &Bound<'_, PyAny>,
    keep: PyReadonlyArrayDyn<'_, bool>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    no_overlap(py, cov, out)?;
    let k = super::c_slice("keep", &keep)?;
    macro_rules! go {
        ($E:ty) => {{
            let c: PyReadonlyArrayDyn<'_, $E> = cov.extract()?;
            let mut o: PyReadwriteArrayDyn<'_, $E> = out.extract()?;
            mask_covariance(
                super::c_slice("cov", &c)?,
                k,
                super::c_slice_mut("out", &mut o)?,
            )
            .map_err(err)
        }};
    }
    match dtype_name("cov", cov)?.as_str() {
        "complex64" => go!(Complex<f32>),
        "complex128" => go!(Complex<f64>),
        other => Err(PyTypeError::new_err(format!(
            "cov must be complex, got {other}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_t<T: Real + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    bases: &Bound<'_, PyAny>,
    complex: bool,
    shape: (usize, usize, usize, usize),
    k: usize,
    lines: Option<usize>,
    solver: Solver,
    t: usize,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let mut bw: PyReadwriteArrayDyn<'_, Complex<T>> = bases.extract()?;
    let b = super::c_slice_mut("bases", &mut bw)?;
    planes_of!(T, complex, x, |p| py
        .detach(|| fit_bases_threads(p, shape, k, lines, solver, b, t))
        .map_err(err))
}

/// `fit_svd_bases`: per-slice bases `(S, C, K)` of `x` `(S, C | 2C, H, W)` into complex `bases`.
#[pyfunction]
#[pyo3(signature = (x, bases, num_virtual_coils, calibration_lines=None, solver="svd", threads=None))]
fn fit_coil_bases_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    bases: &Bound<'_, PyAny>,
    num_virtual_coils: usize,
    calibration_lines: Option<usize>,
    solver: &str,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, x, bases)?;
    let t = threads_of(threads)?;
    let (wide, complex) = coil_kind("x", x)?;
    let shape = shape_of(x)?;
    if shape.len() != 4 {
        return Err(PyValueError::new_err(format!(
            "Expected 4D (S,C,H,W) kspace, got {}D",
            shape.len()
        )));
    }
    let (s, c, _) = coil_shape(&shape, 1, complex)?;
    let sh = (s, c, shape[2], shape[3]);
    let solver = Solver::parse(solver).map_err(err)?;
    let (k, l) = (num_virtual_coils, calibration_lines);
    if wide {
        fit_t::<f64>(py, x, bases, complex, sh, k, l, solver, t)
    } else {
        fit_t::<f32>(py, x, bases, complex, sh, k, l, solver, t)
    }
}

fn apply_t<T: Real + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    bases: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    complex: bool,
    t: usize,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let bshape = shape_of(bases)?;
    let br: PyReadonlyArrayDyn<'_, Complex<T>> = bases.extract()?;
    let b = super::c_slice("bases", &br)?;
    let (s, c, n) = coil_shape(&shape_of(x)?, 1, complex)?;
    if bshape.len() != 3 || bshape[0] != s || bshape[1] != c {
        return Err(PyValueError::new_err(format!(
            "bases shape {bshape:?} incompatible with (S={s}, C={c})"
        )));
    }
    planes_of!(T, complex, x, |xs| planes_mut_of!(T, complex, out, |ys| py
        .detach(|| apply_bases_threads(xs, (s, c, n), b, bshape[2], ys, t))
        .map_err(err)))
}

/// `apply_svd_bases`: `out[s] = bases[s]^H x[s]`, `(S, C | 2C, ...)` into `(S, K | 2K, ...)`.
#[pyfunction]
#[pyo3(signature = (x, bases, out, threads=None))]
fn apply_coil_bases_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    bases: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    no_overlap(py, bases, out)?;
    let t = threads_of(threads)?;
    let (wide, complex) = coil_kind("x", x)?;
    if coil_kind("out", out)? != (wide, complex) {
        return Err(PyTypeError::new_err("out must have the dtype of x"));
    }
    if wide {
        apply_t::<f64>(py, x, bases, out, complex, t)
    } else {
        apply_t::<f32>(py, x, bases, out, complex, t)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(coil_dropout_keep_into, m)?)?;
    m.add_function(wrap_pyfunction!(coil_subset_keep_into, m)?)?;
    m.add_function(wrap_pyfunction!(d50_dead_into, m)?)?;
    m.add_function(wrap_pyfunction!(zero_coils_into, m)?)?;
    m.add_function(wrap_pyfunction!(mask_covariance_into, m)?)?;
    m.add_function(wrap_pyfunction!(fit_coil_bases_into, m)?)?;
    m.add_function(wrap_pyfunction!(apply_coil_bases_into, m)?)
}
