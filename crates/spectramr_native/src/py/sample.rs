//! Bindings of `sample/`: layout conversions, complex encodings, the on-disk -> TorchIO rule,
//! image geometry and the `Image` constructor rules, for the parity tests.

use super::super::core::dtype::DType;
use super::super::core::geometry::Affine;
use super::super::core::scoped_par;
use super::super::kernels::math::Real;
use super::super::kernels::math::permute::permute_into;
use super::super::sample::array::Array;
use super::super::sample::geometry;
use super::super::sample::image::{Domain, Image, Kind};
use super::super::sample::layout::{self, PeAxis, TensorLayout};
use super::plane::{by_dtype, dtype_of, err, no_overlap, same_dtype, shape_of, with_io};
use num_complex::Complex;
use numpy::{Element, PyArray2, PyArrayMethods, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn layout_of(s: &str) -> PyResult<TensorLayout> {
    match s {
        "tio" => Ok(TensorLayout::Tio),
        "canonical" => Ok(TensorLayout::Canonical),
        _ => Err(PyValueError::new_err(format!(
            "layout must be 'tio' or 'canonical', got {s:?}"
        ))),
    }
}

fn check_out(out: &Bound<'_, PyAny>, want: &[usize]) -> PyResult<()> {
    let got = shape_of(out)?;
    if got != want {
        return Err(PyValueError::new_err(format!(
            "out has shape {got:?}, the result is {want:?}"
        )));
    }
    Ok(())
}

/// TorchIO `(C, W, H, D)` <-> canonical `(S, C, PE, RO)` with the declared phase-encode axis.
#[pyfunction]
#[pyo3(signature = (x, out, src, dst, pe_axis))]
fn layout_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    src: &str,
    dst: &str,
    pe_axis: &str,
) -> PyResult<()> {
    let (from, to, pe) = (
        layout_of(src)?,
        layout_of(dst)?,
        PeAxis::parse(pe_axis).map_err(err)?,
    );
    no_overlap(py, x, out)?;
    let shape = shape_of(x)?;
    if shape.len() != 4 {
        return Err(PyValueError::new_err(format!(
            "a {src} volume is 4-D, got shape {shape:?}"
        )));
    }
    let p = layout::perm(from, to, pe);
    check_out(out, &p.map(|a| shape[a]))?;
    by_dtype!(same_dtype(py, x, out)?, T => with_io!(T, x, out, |s, d, sh| {
        let t = scoped_par::threads().map_err(|e| PyValueError::new_err(e.0))?;
        py.detach(|| layout::convert_threads(s, &sh, from, to, pe, d, t)).map(|_| ()).map_err(err)
    }))
}

fn stacked_typed<T: Real + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    dim: Option<isize>,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let shape = shape_of(x)?;
    if let Some(d) = dim {
        let xr: PyReadonlyArrayDyn<'_, Complex<T>> = x.extract()?;
        let mut ow: numpy::PyReadwriteArrayDyn<'_, T> = out.extract()?;
        let (s, o) = (
            super::c_slice("x", &xr)?,
            super::c_slice_mut("out", &mut ow)?,
        );
        let mut want = shape.clone();
        if let Some(c) = (if d < 0 { d + shape.len() as isize } else { d })
            .try_into()
            .ok()
            .and_then(|c: usize| want.get_mut(c))
        {
            *c *= 2;
        }
        check_out(out, &want)?;
        py.detach(|| layout::complex_to_channel_stacked(s, &shape, d, o))
            .map(|_| ())
            .map_err(err)
    } else {
        let xr: PyReadonlyArrayDyn<'_, T> = x.extract()?;
        let mut ow: numpy::PyReadwriteArrayDyn<'_, Complex<T>> = out.extract()?;
        let (s, o) = (
            super::c_slice("x", &xr)?,
            super::c_slice_mut("out", &mut ow)?,
        );
        let mut want = shape.clone();
        if shape.len() >= 3 {
            want[shape.len() - 3] /= 2;
        }
        check_out(out, &want)?;
        py.detach(|| layout::channel_stacked_to_complex(s, &shape, o))
            .map(|_| ())
            .map_err(err)
    }
}

/// `complex_to_channel_stacked(x, dim)` into a real `out`.
#[pyfunction]
#[pyo3(signature = (x, out, dim=-3))]
fn complex_to_channel_stacked_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    dim: isize,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    match (dtype_of(py, "x", x)?, dtype_of(py, "out", out)?) {
        (DType::C64, DType::F32) => stacked_typed::<f32>(py, x, out, Some(dim)),
        (DType::C128, DType::F64) => stacked_typed::<f64>(py, x, out, Some(dim)),
        (a, _) => Err(PyValueError::new_err(format!(
            "expected a complex tensor, got {}",
            a.name()
        ))),
    }
}

/// `channel_stacked_to_complex(x)` into a complex `out`.
#[pyfunction]
fn channel_stacked_to_complex_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    match (dtype_of(py, "x", x)?, dtype_of(py, "out", out)?) {
        (DType::F32, DType::C64) => stacked_typed::<f32>(py, x, out, None),
        (DType::F64, DType::C128) => stacked_typed::<f64>(py, x, out, None),
        (a, _) => Err(PyValueError::new_err(format!(
            "expected float32 or float64, got {}",
            a.name()
        ))),
    }
}

/// `encodings._to_channels_first` of an on-disk array (2-D to 5-D) into a `(C, X, Y, Z)` out.
#[pyfunction]
fn channels_first_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let cf = layout::channels_first(&shape_of(x)?).map_err(err)?;
    check_out(out, &cf.perm.map(|a| cf.view[a]))?;
    by_dtype!(same_dtype(py, x, out)?, T => with_io!(T, x, out, |s, d, _sh| {
        py.detach(|| permute_into(s, &cf.view, &cf.perm, d)).map_err(err)
    }))
}

fn affine_of(a: &PyReadonlyArray2<'_, f64>) -> PyResult<Affine> {
    let v = a.as_array();
    if v.shape() != [4, 4] {
        return Err(PyValueError::new_err(format!(
            "Affine shape must be (4, 4), not {:?}",
            v.shape()
        )));
    }
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = v[[i, j]];
        }
    }
    Ok(out)
}

/// `{spacing, origin, orientation}` of an affine, as `Image` derives them.
#[pyfunction]
fn geometry_of<'py>(
    py: Python<'py>,
    affine: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let a = affine_of(&affine)?;
    let d = PyDict::new(py);
    d.set_item("spacing", geometry::spacing(&a).to_vec())?;
    d.set_item("origin", geometry::origin(&a).to_vec())?;
    let codes: Vec<Option<String>> = geometry::orientation(&a)
        .map_err(err)?
        .iter()
        .map(|c| c.map(String::from))
        .collect();
    d.set_item("orientation", codes)?;
    Ok(d)
}

/// The affine after a CropOrPad plan: the pad's origin shift (`-pad_ini`), then the crop's.
#[pyfunction]
#[pyo3(signature = (affine, padding=None, cropping=None))]
fn affine_after<'py>(
    py: Python<'py>,
    affine: PyReadonlyArray2<'py, f64>,
    padding: Option<[i64; 6]>,
    cropping: Option<[i64; 6]>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut a = affine_of(&affine)?;
    if let Some(p) = padding {
        a = geometry::shift(&a, [-p[0], -p[2], -p[4]]);
    }
    if let Some(c) = cropping {
        a = geometry::shift(&a, [c[0], c[2], c[4]]);
    }
    let out = PyArray2::<f64>::zeros(py, [4, 4], false);
    {
        let mut w = out.readwrite();
        let mut v = w.as_array_mut();
        for i in 0..4 {
            for j in 0..4 {
                v[[i, j]] = a[i][j];
            }
        }
    }
    Ok(out)
}

/// What `Image(tensor=x, affine=affine, type=kind)` reports: the held dtype after the
/// constructor's rules, the shapes and the derived geometry.
#[pyfunction]
#[pyo3(signature = (x, affine=None, kind="intensity", domain="image"))]
fn image_info<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    affine: Option<PyReadonlyArray2<'py, f64>>,
    kind: &str,
    domain: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let kind = match kind {
        "intensity" => Kind::Scalar,
        "label" => Kind::Label,
        _ => {
            return Err(PyValueError::new_err(format!(
                "image type must be one of ('intensity', 'label'), got {kind:?}"
            )));
        }
    };
    let domain = match domain {
        "image" => Domain::Image,
        "kspace" => Domain::KSpace,
        _ => {
            return Err(PyValueError::new_err(format!(
                "domain must be 'image' or 'kspace', got {domain:?}"
            )));
        }
    };
    let a = affine.as_ref().map(affine_of).transpose()?;
    let shape = shape_of(x)?;
    let img = by_dtype!(dtype_of(py, "x", x)?, T => {
        let xr: PyReadonlyArrayDyn<'_, T> = x.extract()?;
        let arr = Array::borrowed(&shape, super::c_slice("x", &xr)?).map_err(err)?;
        Image::new(arr, a, kind, domain).map(|i| (i.data().dtype(), i.spatial_shape(), i.num_channels(), i.is_2d(), i.spacing(), i.origin(), i.memory()))
            .map_err(err)
    })?;
    let d = PyDict::new(py);
    d.set_item("dtype", img.0.name())?;
    d.set_item("spatial_shape", img.1.to_vec())?;
    d.set_item("num_channels", img.2)?;
    d.set_item("is_2d", img.3)?;
    d.set_item("spacing", img.4.to_vec())?;
    d.set_item("origin", img.5.to_vec())?;
    d.set_item("memory", img.6)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(layout_into, m)?)?;
    m.add_function(wrap_pyfunction!(complex_to_channel_stacked_into, m)?)?;
    m.add_function(wrap_pyfunction!(channel_stacked_to_complex_into, m)?)?;
    m.add_function(wrap_pyfunction!(channels_first_into, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_of, m)?)?;
    m.add_function(wrap_pyfunction!(affine_after, m)?)?;
    m.add_function(wrap_pyfunction!(image_info, m)?)
}
