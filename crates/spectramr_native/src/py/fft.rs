//! Python bindings of `kernels/fft`: C-contiguous complex64 or complex128 numpy arrays in, the
//! caller's array out (`*_into`) or a new one, GIL released around the transform.
//! `fft2c`/`ifft2c` are the owner's convention over the last two axes; `fftc_into` /
//! `fftc_inplace` take any strictly increasing axes and `convention` = "centred" | "torchio".
//! `fourier_shift_inplace` and `shift_kspace_inplace` are `kernels/shift` on the last two axes.

#[cfg(feature = "parity")]
use super::super::core::names::{List, Names};
use super::super::kernels::fft::{self, Conv, Dir, FftReal};
#[cfg(feature = "parity")]
use super::super::kernels::math::Real;
#[cfg(feature = "parity")]
use super::super::kernels::shift;
use super::alloc;
use super::plane::err;
use num_complex::Complex;
use numpy::{
    Element, PyArrayDescrMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

#[cfg(feature = "parity")]
const CONVENTIONS: Names<Conv> = Names::pairs(
    &[("centred", Conv::Centred), ("torchio", Conv::TorchIo)],
    "convention {name:?} is not one of {legal}",
    List::Brackets,
);

#[cfg(feature = "parity")]
fn conv_of(name: &str) -> PyResult<Conv> {
    CONVENTIONS.parse(name).map_err(|r| err(r.into()))
}

#[cfg(feature = "parity")]
fn dir_of(inverse: bool) -> Dir {
    if inverse { Dir::Inverse } else { Dir::Forward }
}

/// Axes normalised (negative from the end) and sorted; duplicates and out-of-range refused.
fn axes_of(axes: &[isize], ndim: usize) -> PyResult<Vec<usize>> {
    let mut out = Vec::with_capacity(axes.len());
    for &a in axes {
        let k = if a < 0 { a + ndim as isize } else { a };
        if k < 0 || k as usize >= ndim {
            return Err(PyValueError::new_err(format!(
                "axis {a} out of range for {ndim} dims"
            )));
        }
        out.push(k as usize);
    }
    out.sort_unstable();
    if out.is_empty() || out.windows(2).any(|w| w[0] == w[1]) {
        return Err(PyValueError::new_err(format!(
            "axes {axes:?} must be non-empty and distinct"
        )));
    }
    Ok(out)
}

/// 0 for complex64, 1 for complex128; a TypeError otherwise.
fn width(py: Python<'_>, name: &str, a: &Bound<'_, PyAny>) -> PyResult<u8> {
    let arr = a.cast::<PyUntypedArray>().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a numpy array (complex64 or complex128)"
        ))
    })?;
    let dt = arr.dtype();
    if dt.is_equiv_to(&numpy::dtype::<Complex<f32>>(py)) {
        Ok(0)
    } else if dt.is_equiv_to(&numpy::dtype::<Complex<f64>>(py)) {
        Ok(1)
    } else {
        Err(PyTypeError::new_err(format!(
            "{name} must be complex64 or complex128, got {dt}"
        )))
    }
}

fn run_into<T: FftReal>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    axes: &[isize],
    dir: Dir,
    conv: Conv,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let shares = py
        .import("numpy")?
        .getattr("may_share_memory")?
        .call1((x, out))?;
    if shares.is_truthy()? {
        return Err(PyValueError::new_err(
            "out must not overlap x; use fftc_inplace",
        ));
    }
    let xr: PyReadonlyArrayDyn<'_, Complex<T>> = x.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<T>> = out.extract()?;
    if xr.shape() != ow.shape() {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: x {:?} vs out {:?}",
            xr.shape(),
            ow.shape()
        )));
    }
    let shape = xr.shape().to_vec();
    let ax = axes_of(axes, shape.len())?;
    let src = super::c_slice("x", &xr)?;
    let dst = super::c_slice_mut("out", &mut ow)?;
    py.detach(|| fft::transform_into(src, dst, &shape, &ax, dir, conv))
        .map_err(err)
}

fn dispatch_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    axes: &[isize],
    dir: Dir,
    conv: Conv,
) -> PyResult<()> {
    let w = width(py, "x", x)?;
    if width(py, "out", out)? != w {
        return Err(PyTypeError::new_err("out must have the dtype of x"));
    }
    if w == 0 {
        run_into::<f32>(py, x, out, axes, dir, conv)
    } else {
        run_into::<f64>(py, x, out, axes, dir, conv)
    }
}

#[cfg(feature = "parity")]
fn run_inplace<T: FftReal>(
    x: &Bound<'_, PyAny>,
    axes: &[isize],
    dir: Dir,
    conv: Conv,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let mut w: PyReadwriteArrayDyn<'_, Complex<T>> = x.extract()?;
    let shape = w.shape().to_vec();
    let ax = axes_of(axes, shape.len())?;
    let buf = super::c_slice_mut("x", &mut w)?;
    x.py()
        .detach(|| fft::transform_inplace(buf, &shape, &ax, dir, conv))
        .map_err(err)
}

fn alloc_like<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let shape = x.cast::<PyUntypedArray>()?.shape().to_vec();
    Ok(if width(py, "x", x)? == 0 {
        alloc::empty::<Complex<f32>>(py, &shape, false)?.into_any()
    } else {
        alloc::empty::<Complex<f64>>(py, &shape, false)?.into_any()
    })
}

/// Centred transform of `x` over `axes` into `out` (same shape and dtype, not overlapping `x`).
#[pyfunction]
#[pyo3(signature = (x, out, axes, inverse=false, convention="centred"))]
#[cfg(feature = "parity")]
fn fftc_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    axes: Vec<isize>,
    inverse: bool,
    convention: &str,
) -> PyResult<()> {
    dispatch_into(py, x, out, &axes, dir_of(inverse), conv_of(convention)?)
}

/// [`fftc_into`] in place on `x`.
#[pyfunction]
#[pyo3(signature = (x, axes, inverse=false, convention="centred"))]
#[cfg(feature = "parity")]
fn fftc_inplace(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    axes: Vec<isize>,
    inverse: bool,
    convention: &str,
) -> PyResult<()> {
    let (dir, conv) = (dir_of(inverse), conv_of(convention)?);
    if width(py, "x", x)? == 0 {
        run_inplace::<f32>(x, &axes, dir, conv)
    } else {
        run_inplace::<f64>(x, &axes, dir, conv)
    }
}

/// `fft2c` over the last two axes into `out`.
#[pyfunction]
fn fft2c_into(py: Python<'_>, x: &Bound<'_, PyAny>, out: &Bound<'_, PyAny>) -> PyResult<()> {
    dispatch_into(py, x, out, &[-2, -1], Dir::Forward, Conv::Centred)
}

/// `fft2c(x)` as a new array of x's dtype.
#[pyfunction]
fn fft2c<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let out = alloc_like(py, x)?;
    dispatch_into(py, x, &out, &[-2, -1], Dir::Forward, Conv::Centred)?;
    Ok(out)
}

/// `ifft2c(x)` as a new array of x's dtype.
#[pyfunction]
fn ifft2c<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let out = alloc_like(py, x)?;
    dispatch_into(py, x, &out, &[-2, -1], Dir::Inverse, Conv::Centred)?;
    Ok(out)
}

#[cfg(feature = "parity")]
fn shift_run<T: FftReal + Real>(
    x: &Bound<'_, PyAny>,
    shifts: Option<&[(f32, f32)]>,
    ramp: (f64, f64),
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let mut w: PyReadwriteArrayDyn<'_, Complex<T>> = x.extract()?;
    let s = w.shape().to_vec();
    if s.len() < 2 {
        return Err(PyValueError::new_err("x needs (..., H, W)"));
    }
    let hw = (s[s.len() - 2], s[s.len() - 1]);
    let buf = super::c_slice_mut("x", &mut w)?;
    let t = super::super::core::scoped_par::threads().map_err(|e| err(e.into()))?;
    x.py()
        .detach(|| match shifts {
            Some(sh) => shift::fourier_shift(buf, hw, sh, t),
            None => shift::shift_kspace(buf, hw, ramp.0, ramp.1),
        })
        .map_err(err)
}

/// `subpixel_registration.fourier_shift` in place on the `(H, W)` planes of `x`, plane `p` moved
/// by `shifts[p] = (dy, dx)` pixels (float32, as the owner reads them).
#[pyfunction]
#[cfg(feature = "parity")]
fn fourier_shift_inplace(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    shifts: Vec<(f32, f32)>,
) -> PyResult<()> {
    if width(py, "x", x)? == 0 {
        shift_run::<f32>(x, Some(&shifts), (0.0, 0.0))
    } else {
        shift_run::<f64>(x, Some(&shifts), (0.0, 0.0))
    }
}

/// `m4raw_registration.shift_kspace` in place on the `(H, W)` planes of centred k-space `x`.
#[pyfunction]
#[cfg(feature = "parity")]
fn shift_kspace_inplace(py: Python<'_>, x: &Bound<'_, PyAny>, dy: f64, dx: f64) -> PyResult<()> {
    if width(py, "x", x)? == 0 {
        shift_run::<f32>(x, None, (dy, dx))
    } else {
        shift_run::<f64>(x, None, (dy, dx))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(fourier_shift_inplace, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(shift_kspace_inplace, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(fftc_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(fftc_inplace, m)?)?;
    m.add_function(wrap_pyfunction!(fft2c_into, m)?)?;
    m.add_function(wrap_pyfunction!(fft2c, m)?)?;
    m.add_function(wrap_pyfunction!(ifft2c, m)?)
}
