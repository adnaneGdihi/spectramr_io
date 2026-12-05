//! The pixel work of the stock operations: each function reads its input tensors in place
//! (`tensor::readable`), runs a `transforms::` kernel with the GIL released and returns a new
//! tensor over a Rust buffer (`tensor::alloc`). Nothing is written into an input.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::Result;
use super::super::super::core::reader::{Sample, cast, cast_mut};
use super::super::super::kernels::math::pad::PadMode;
use super::super::super::sample::geometry::shift;
use super::super::super::transforms::{intensity, spatial};
use super::super::plane::{affine_of, err, threads_of, torch_dtype};
use super::fill::fill_bytes;
use super::tensor::{alloc, readable, view};
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// `x` gathered through `maps` (fill bytes for padded positions).
fn gathered<'py>(
    x: &Bound<'py, PyAny>,
    maps: Vec<Vec<isize>>,
    fill: Vec<u8>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = x.py();
    let v = view(x)?;
    let out = spatial::out_shape(&maps);
    let t = threads_of(None)?;
    alloc(py, &x.getattr("dtype")?, &out, |dst| {
        // SAFETY: `x` is held by the caller's frame for the whole call.
        let src = unsafe { v.bytes() };
        spatial::gather_bytes(src, v.itemsize, &v.shape, &maps, &fill, dst, t)
    })
}

fn zero(itemsize: usize) -> Vec<u8> {
    vec![0; itemsize]
}

/// `x` without `bounds = (w0, w1, h0, h1, d0, d1)` voxels at the start/end of each spatial axis.
#[pyfunction]
fn plane_crop<'py>(x: &Bound<'py, PyAny>, bounds: [usize; 6]) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let v = view(&x)?;
    let ini = [bounds[0], bounds[2], bounds[4]];
    let mut fin = [0usize; 3];
    for a in 0..3 {
        fin[a] = v.shape[a + 1]
            .checked_sub(bounds[2 * a + 1])
            .ok_or_else(|| {
                PyValueError::new_err(format!("crop {bounds:?} exceeds shape {:?}", v.shape))
            })?;
    }
    let maps = spatial::crop(&v.shape, ini, fin).map_err(err)?;
    gathered(&x, maps, zero(v.itemsize))
}

/// `x` flipped along spatial `axes` (0, 1, 2).
#[pyfunction]
fn plane_flip<'py>(x: &Bound<'py, PyAny>, axes: Vec<usize>) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let v = view(&x)?;
    let maps = spatial::flip(&v.shape, &axes).map_err(err)?;
    gathered(&x, maps, zero(v.itemsize))
}

/// `x` padded by `bounds` with `mode` (a numpy mode name; `value` is the constant).
#[pyfunction]
fn plane_pad<'py>(
    x: &Bound<'py, PyAny>,
    bounds: [usize; 6],
    mode: &str,
    value: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let v = view(&x)?;
    let mode = PadMode::parse(mode).map_err(err)?;
    let maps = spatial::pad(&v.shape, bounds, mode).map_err(err)?;
    let dtype = x.getattr("dtype")?.str()?.to_string();
    // SAFETY: `x` is held for the whole call.
    let fill = fill_bytes(&dtype, v.itemsize, mode, value, unsafe { v.bytes() }).map_err(err)?;
    gathered(&x, maps, fill)
}

/// A copy of `x` in a new Rust buffer (the copy-on-write materialisation).
#[pyfunction]
fn plane_clone<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    clone_tensor(x)
}

pub fn clone_tensor<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let v = view(&x)?;
    alloc(x.py(), &x.getattr("dtype")?, &v.shape, |dst| {
        // SAFETY: `x` is held for the whole call.
        dst.copy_from_slice(unsafe { v.bytes() });
        Ok(())
    })
}

/// The affine with its origin moved to voxel `v`: crop passes `ini`, pad `-pad_ini`.
#[pyfunction]
fn plane_affine_shift<'py>(
    affine: PyReadonlyArray2<'py, f64>,
    v: [i64; 3],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = shift(&affine_of(&affine)?, v);
    let rows: Vec<Vec<f64>> = s.iter().map(|r| r.to_vec()).collect();
    PyArray2::from_vec2(affine.py(), &rows).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Runs `$body` with `$T` bound to f32 or f64 after the dtype of `$x`.
macro_rules! real {
    ($x:expr, $T:ident => $body:expr) => {{
        let name = $x.getattr("dtype")?.str()?.to_string();
        match torch_dtype(&name) {
            Some(DType::F32) => {
                type $T = f32;
                $body
            }
            Some(DType::F64) => {
                type $T = f64;
                $body
            }
            _ => Err(PyTypeError::new_err(format!(
                "this operation runs on float32 or float64 data, got {name}"
            ))),
        }
    }};
}

fn typed<T: Sample>(b: &[u8]) -> Result<&[T]> {
    cast(b, b.len() / std::mem::size_of::<T>())
}

fn typed_mut<T: Sample>(b: &mut [u8]) -> Result<&mut [T]> {
    let n = b.len() / std::mem::size_of::<T>();
    cast_mut(b, n)
}

/// `(x - mean) / std` over all voxels or the non-zero voxels of `mask`; None when std is 0.
#[pyfunction]
#[pyo3(signature = (x, mask=None))]
fn plane_znorm<'py>(
    x: &Bound<'py, PyAny>,
    mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let x = readable(x, "image data")?;
    let v = view(&x)?;
    let m = mask.map(|m| readable(m, "mask")).transpose()?;
    let mv = m.as_ref().map(view).transpose()?;
    if mv
        .as_ref()
        .is_some_and(|mv| mv.itemsize != 1 || mv.shape != v.shape)
    {
        return Err(PyValueError::new_err(
            "the mask must be a bool tensor of the image's shape",
        ));
    }
    let t = threads_of(None)?;
    let mut ok = true;
    let out = real!(x, T => alloc(x.py(), &x.getattr("dtype")?, &v.shape, |dst| {
        // SAFETY: `x` and the mask are held for the whole call.
        let (src, mb) = unsafe { (v.bytes(), mv.as_ref().map(|m| m.bytes())) };
        ok = intensity::znorm(typed::<T>(src)?, mb, typed_mut::<T>(dst)?, t)?;
        Ok(())
    }))?;
    Ok(ok.then_some(out))
}

/// Per-channel gamma (`gammas[c]`), or its inverse.
#[pyfunction]
fn plane_gamma<'py>(
    x: &Bound<'py, PyAny>,
    gammas: Vec<f64>,
    invert: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let v = view(&x)?;
    let t = threads_of(None)?;
    let channels = v.shape.first().copied().unwrap_or(0);
    real!(x, T => alloc(x.py(), &x.getattr("dtype")?, &v.shape, |dst| {
        // SAFETY: `x` is held for the whole call.
        intensity::gamma(typed::<T>(unsafe { v.bytes() })?, channels, &gammas, invert, typed_mut::<T>(dst)?, t)
    }))
}

/// `x + (z * std + mean)` (`negate` subtracts it), `z` a float32 standard-normal field.
#[pyfunction]
fn plane_noise<'py>(
    x: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    mean: f32,
    std: f32,
    negate: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let z = readable(z, "noise")?;
    let (v, zv) = (view(&x)?, view(&z)?);
    if zv.itemsize != 4 || zv.shape != v.shape {
        return Err(PyValueError::new_err(
            "the noise must be float32 of the image's shape",
        ));
    }
    let t = threads_of(None)?;
    real!(x, T => alloc(x.py(), &x.getattr("dtype")?, &v.shape, |dst| {
        // SAFETY: `x` and `z` are held for the whole call.
        let (src, zs) = unsafe { (v.bytes(), zv.bytes()) };
        intensity::add_noise(typed::<T>(src)?, typed::<f32>(zs)?, mean, std, negate, typed_mut::<T>(dst)?, t)
    }))
}

/// `x * exp(polynomial)` (or divided by it), the field broadcast over channels.
#[pyfunction]
fn plane_bias<'py>(
    x: &Bound<'py, PyAny>,
    order: usize,
    coefficients: Vec<f64>,
    invert: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let x = readable(x, "image data")?;
    let v = view(&x)?;
    let s = &v.shape;
    if s.len() != 4 {
        return Err(PyValueError::new_err(format!(
            "a volume is (C, X, Y, Z), got {s:?}"
        )));
    }
    let t = threads_of(None)?;
    let spatial_shape = [s[1], s[2], s[3]];
    real!(x, T => alloc(x.py(), &x.getattr("dtype")?, &v.shape, |dst| {
        let field = intensity::bias_field(spatial_shape, order, &coefficients, invert)?;
        // SAFETY: `x` is held for the whole call.
        intensity::multiply_field(typed::<T>(unsafe { v.bytes() })?, &field, typed_mut::<T>(dst)?, t)
    }))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_crop, m)?)?;
    m.add_function(wrap_pyfunction!(plane_flip, m)?)?;
    m.add_function(wrap_pyfunction!(plane_pad, m)?)?;
    m.add_function(wrap_pyfunction!(plane_clone, m)?)?;
    m.add_function(wrap_pyfunction!(plane_affine_shift, m)?)?;
    m.add_function(wrap_pyfunction!(plane_znorm, m)?)?;
    m.add_function(wrap_pyfunction!(plane_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(plane_noise, m)?)?;
    m.add_function(wrap_pyfunction!(plane_bias, m)?)
}
