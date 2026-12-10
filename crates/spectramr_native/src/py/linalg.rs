//! Python bindings of `kernels/linalg`: Hermitian eigh, coil Gram, coil mixing, ZCA whitener.
//! Coil data is complex `(pre, C, post...)` or interleaved real `(pre, 2C, post...)`. Outputs are
//! the caller's, checked for overlap; the GIL is released around every kernel.

#[cfg(feature = "parity")]
use super::super::core::scoped_par;
#[cfg(feature = "parity")]
use super::super::kernels::linalg::{C64, Eigh, gram::gram_threads, zca::zca};
use super::super::kernels::linalg::{Planes, PlanesMut, mix::mix_threads};
use super::super::kernels::math::Real;
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
#[cfg(feature = "parity")]
use numpy::PyUntypedArrayMethods;
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// `(real type is f64, data is complex)` of a coil array's dtype.
pub fn coil_kind(name: &str, a: &Bound<'_, PyAny>) -> PyResult<(bool, bool)> {
    match dtype_name(name, a)?.as_str() {
        "complex64" => Ok((false, true)),
        "complex128" => Ok((true, true)),
        "float32" => Ok((false, false)),
        "float64" => Ok((true, false)),
        other => Err(PyTypeError::new_err(format!(
            "{name} must be complex64, complex128 or interleaved float32 / float64, got {other}"
        ))),
    }
}

/// `(pre, coils, post)` of `shape` with the coil axis at 1 (`pre` = shape[0]) or 0 (`pre` = 1).
pub fn coil_shape(shape: &[usize], axis: usize, complex: bool) -> PyResult<(usize, usize, usize)> {
    if shape.len() <= axis {
        return Err(PyValueError::new_err(format!(
            "coil data needs more than {axis} dims"
        )));
    }
    let ch = shape[axis];
    if !complex && !ch.is_multiple_of(2) {
        return Err(PyValueError::new_err(format!(
            "interleaved real coil data needs an even channel count, got {ch}"
        )));
    }
    let pre: usize = shape[..axis].iter().product();
    let post: usize = shape[axis + 1..].iter().product();
    Ok((pre, if complex { ch } else { ch / 2 }, post))
}

/// Read-only coil data of `x` as [`Planes`], bound to `$p` for `$body`.
macro_rules! planes_of {
    ($T:ty, $complex:expr, $x:expr, |$p:ident| $body:expr) => {{
        if $complex {
            let a: PyReadonlyArrayDyn<'_, Complex<$T>> = $x.extract()?;
            let $p = Planes::Complex(super::c_slice("x", &a)?);
            $body
        } else {
            let a: PyReadonlyArrayDyn<'_, $T> = $x.extract()?;
            let $p = Planes::Pairs(super::c_slice("x", &a)?);
            $body
        }
    }};
}
#[cfg(feature = "parity")]
pub(super) use planes_of;

/// Writable coil data of `out` as [`PlanesMut`].
macro_rules! planes_mut_of {
    ($T:ty, $complex:expr, $o:expr, |$p:ident| $body:expr) => {{
        if $complex {
            let mut a: PyReadwriteArrayDyn<'_, Complex<$T>> = $o.extract()?;
            let $p = PlanesMut::Complex(super::c_slice_mut("out", &mut a)?);
            $body
        } else {
            let mut a: PyReadwriteArrayDyn<'_, $T> = $o.extract()?;
            let $p = PlanesMut::Pairs(super::c_slice_mut("out", &mut a)?);
            $body
        }
    }};
}
#[cfg(feature = "parity")]
pub(super) use planes_mut_of;

/// Hermitian eigendecomposition of `a` `(..., n, n)` complex128 (lower triangle read) into `w`
/// `(..., n)` float64 ascending and `v` `(..., n, n)` complex128 (eigenvectors as columns).
#[pyfunction]
#[pyo3(signature = (a, w, v, threads=None))]
#[cfg(feature = "parity")]
fn eigh_into(
    py: Python<'_>,
    a: PyReadonlyArrayDyn<'_, C64>,
    mut w: PyReadwriteArrayDyn<'_, f64>,
    mut v: PyReadwriteArrayDyn<'_, C64>,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, a.as_any(), w.as_any())?;
    no_overlap(py, a.as_any(), v.as_any())?;
    no_overlap(py, w.as_any(), v.as_any())?;
    let t = threads_of(threads)?;
    let shape = a.shape().to_vec();
    let n = *shape.last().unwrap_or(&0);
    if shape.len() < 2 || shape[shape.len() - 2] != n || v.shape() != shape.as_slice() {
        return Err(PyValueError::new_err(format!(
            "a and v must be (..., n, n), got {shape:?}"
        )));
    }
    if w.shape() != &shape[..shape.len() - 1] {
        return Err(PyValueError::new_err("w must be (..., n)"));
    }
    let (s, ws, vs) = (
        super::c_slice("a", &a)?,
        super::c_slice_mut("w", &mut w)?,
        super::c_slice_mut("v", &mut v)?,
    );
    if n == 0 {
        return Ok(());
    }
    let mut pairs: Vec<(&mut [f64], &mut [C64])> = ws
        .chunks_exact_mut(n)
        .zip(vs.chunks_exact_mut(n * n))
        .collect();
    py.detach(|| {
        scoped_par::try_for_each_run(&mut pairs, 1, t, |first, run| {
            let mut e = Eigh::new(n);
            for (k, (wk, vk)) in run.iter_mut().enumerate() {
                let i = first + k;
                e.run(&s[i * n * n..(i + 1) * n * n], wk, vk)?;
            }
            Ok(())
        })
    })
    .map_err(err)
}

#[cfg(feature = "parity")]
#[allow(clippy::too_many_arguments)]
fn gram_t<T: Real + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    complex: bool,
    shape: (usize, usize, usize),
    cols: (usize, usize),
    mask: Option<&[u8]>,
    pooled: bool,
    t: usize,
) -> PyResult<usize>
where
    Complex<T>: Element,
{
    let mut o: PyReadwriteArrayDyn<'_, C64> = out.extract()?;
    let os = super::c_slice_mut("out", &mut o)?;
    planes_of!(T, complex, x, |p| py
        .detach(|| gram_threads(p, shape, cols.0..cols.1, mask, pooled, os, t))
        .map_err(err))
}

/// `x x^H / count` per slice of `x` `(pre, C, post...)` (or `(C, post...)` with `pooled`)
/// over the flattened post columns `cols` and `mask`; `out` complex128. Returns the count.
#[pyfunction]
#[pyo3(signature = (x, out, cols=None, mask=None, pooled=false, threads=None))]
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "parity")]
fn coil_gram_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    cols: Option<(usize, usize)>,
    mask: Option<PyReadonlyArrayDyn<'_, u8>>,
    pooled: bool,
    threads: Option<usize>,
) -> PyResult<usize> {
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    let (wide, complex) = coil_kind("x", x)?;
    let shape = coil_shape(&shape_of(x)?, 1, complex)?;
    let m = mask
        .as_ref()
        .map(|m| super::c_slice("mask", m))
        .transpose()?;
    let cols = cols.unwrap_or((0, shape.2));
    if wide {
        gram_t::<f64>(py, x, out, complex, shape, cols, m, pooled, t)
    } else {
        gram_t::<f32>(py, x, out, complex, shape, cols, m, pooled, t)
    }
}

fn mix_t<T: Real + Element>(
    py: Python<'_>,
    m: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    complex: bool,
    t: usize,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let ms_shape = shape_of(m)?;
    let mr: PyReadonlyArrayDyn<'_, Complex<T>> = m.extract()?;
    let ms = super::c_slice("m", &mr)?;
    let (pre, c, post) = coil_shape(&shape_of(x)?, 1, complex)?;
    let per_slice = ms_shape.len() == 3;
    let k = ms_shape[ms_shape.len() - 2];
    if ms_shape.len() < 2 || ms_shape[ms_shape.len() - 1] != c || (per_slice && ms_shape[0] != pre)
    {
        return Err(PyValueError::new_err(format!(
            "m must be (K, {c}) or ({pre}, K, {c}), got {ms_shape:?}"
        )));
    }
    planes_of!(T, complex, x, |xs| planes_mut_of!(T, complex, out, |ys| py
        .detach(|| mix_threads(ms, per_slice, xs, (pre, c, post), k, ys, t))
        .map_err(err)))
}

/// `out[p, k] = sum_c m[(p,) k, c] x[p, c]` along axis 1; `m` complex of `x`'s precision.
#[pyfunction]
#[pyo3(signature = (m, x, out, threads=None))]
fn coil_mix_into(
    py: Python<'_>,
    m: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    no_overlap(py, m, out)?;
    let t = threads_of(threads)?;
    let (wide, complex) = coil_kind("x", x)?;
    if coil_kind("out", out)? != (wide, complex) {
        return Err(PyTypeError::new_err("out must have the dtype of x"));
    }
    if wide {
        mix_t::<f64>(py, m, x, out, complex, t)
    } else {
        mix_t::<f32>(py, m, x, out, complex, t)
    }
}

/// `zca_whitener` (with `coil_whitening._Basis`'s kept block): `whiten` and `unwhiten` complex64
/// `(C, C)`; `cov` complex64 or complex128 (its dtype sets the Hermitian tolerance). Returns
/// `(condition, kept)`.
#[pyfunction]
#[pyo3(signature = (cov, whiten, unwhiten, keep=None, max_condition=1e6))]
#[cfg(feature = "parity")]
fn zca_whitener_into(
    py: Python<'_>,
    cov: &Bound<'_, PyAny>,
    mut whiten: PyReadwriteArrayDyn<'_, Complex<f32>>,
    mut unwhiten: PyReadwriteArrayDyn<'_, Complex<f32>>,
    keep: Option<PyReadonlyArrayDyn<'_, bool>>,
    max_condition: f64,
) -> PyResult<(f64, usize)> {
    no_overlap(py, cov, whiten.as_any())?;
    no_overlap(py, cov, unwhiten.as_any())?;
    no_overlap(py, whiten.as_any(), unwhiten.as_any())?;
    if let Some(k) = &keep {
        no_overlap(py, k.as_any(), whiten.as_any())?;
        no_overlap(py, k.as_any(), unwhiten.as_any())?;
    }
    let shape = shape_of(cov)?;
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err(format!(
            "cov must be a square [C, C] matrix, got shape {shape:?}."
        )));
    }
    let n = shape[0];
    let (values, eps): (Vec<C64>, f64) = match dtype_name("cov", cov)?.as_str() {
        "complex64" => {
            let a: PyReadonlyArrayDyn<'_, Complex<f32>> = cov.extract()?;
            let s = super::c_slice("cov", &a)?;
            (
                s.iter()
                    .map(|z| C64::new(z.re.into(), z.im.into()))
                    .collect(),
                f32::EPSILON.into(),
            )
        }
        "complex128" => {
            let a: PyReadonlyArrayDyn<'_, C64> = cov.extract()?;
            (super::c_slice("cov", &a)?.to_vec(), f64::EPSILON)
        }
        other => {
            return Err(PyTypeError::new_err(format!(
                "cov must be complex, got {other}"
            )));
        }
    };
    let k = keep
        .as_ref()
        .map(|k| super::c_slice("keep", k))
        .transpose()?;
    let z = py
        .detach(|| zca(&values, n, k, eps, max_condition))
        .map_err(err)?;
    narrow(&mut whiten, &z.whiten, n)?;
    narrow(&mut unwhiten, &z.unwhiten, n)?;
    Ok((z.condition, z.kept))
}

/// `src` rounded to complex64 into the `(n, n)` output, as the owner's final cast.
#[cfg(feature = "parity")]
fn narrow(o: &mut PyReadwriteArrayDyn<'_, Complex<f32>>, src: &[C64], n: usize) -> PyResult<()> {
    if o.shape() != [n, n] {
        return Err(PyValueError::new_err(format!("outputs must be ({n}, {n})")));
    }
    for (d, s) in super::c_slice_mut("out", o)?.iter_mut().zip(src) {
        *d = Complex::new(s.re as f32, s.im as f32);
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(eigh_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(coil_gram_into, m)?)?;
    m.add_function(wrap_pyfunction!(coil_mix_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(zca_whitener_into, m)?)?;
    Ok(())
}
