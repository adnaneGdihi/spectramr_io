//! Python binding of `degrade::volume`: `degrade_volume_into(axis, x, out, theta, master_seed,
//! geometry, options=None, draws=None, inputs=None, threads=None)`, the 5-D sibling of
//! `degrade_into`. `x` is `(B, C, D, H, W)` complex64 or float32 and `out` has its shape and
//! dtype; `geometry` is a dict of the owner's `AcquisitionGeometry` fields (`mode` required:
//! `multislice_2d` or `volume_3d`; `voxel_mm`, `slice_thickness_mm`, `slice_gap_mm`,
//! `slice_order`, `line_order`, `b0_axis` optional). The GIL is released around the kernel.

use super::super::degrade::volume::geometry::{Fields, Geometry};
use super::super::degrade::volume::{self, VolumeCall};
use super::super::degrade::{Data, DataMut};
use super::degrade::{draws_of, opts_of};
use super::degrade_inputs::inputs_of;
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

const KEYS: [&str; 7] = [
    "mode",
    "voxel_mm",
    "slice_thickness_mm",
    "slice_gap_mm",
    "slice_order",
    "line_order",
    "b0_axis",
];

pub(super) fn geometry_of(d: &Bound<'_, PyDict>) -> PyResult<Geometry> {
    if let Some((k, _)) = d.iter().find(|(k, _)| {
        k.extract::<String>()
            .is_ok_and(|k| !KEYS.contains(&k.as_str()))
    }) {
        return Err(PyTypeError::new_err(format!(
            "geometry has no field {k}; fields: {KEYS:?}"
        )));
    }
    let get = |k: &str| d.get_item(k).ok().flatten().filter(|v| !v.is_none());
    let f = Fields {
        mode: get("mode").map(|v| v.extract()).transpose()?,
        voxel_mm: get("voxel_mm").map(|v| v.extract()).transpose()?,
        slice_thickness_mm: get("slice_thickness_mm").map(|v| v.extract()).transpose()?,
        slice_gap_mm: get("slice_gap_mm").map(|v| v.extract()).transpose()?,
        slice_order: get("slice_order").map(|v| v.extract()).transpose()?,
        line_order: get("line_order").map(|v| v.extract()).transpose()?,
        b0_axis: get("b0_axis").map(|v| v.extract()).transpose()?,
    };
    Geometry::from_fields(&f).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (axis, x, out, theta, master_seed, geometry, options=None, draws=None, inputs=None, threads=None))]
#[allow(clippy::too_many_arguments)]
fn degrade_volume_into(
    py: Python<'_>,
    axis: &str,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    theta: f64,
    master_seed: Option<i128>,
    geometry: &Bound<'_, PyDict>,
    options: Option<&Bound<'_, PyDict>>,
    draws: Option<&Bound<'_, PyDict>>,
    inputs: Option<&Bound<'_, PyDict>>,
    threads: Option<usize>,
) -> PyResult<()> {
    for (name, a) in [("x", x), ("out", out)] {
        if a.getattr("is_cuda")
            .and_then(|v| v.is_truthy())
            .unwrap_or(false)
        {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "degrade_volume_into: {name} is a CUDA tensor; this is the host call (numpy). \
                 Run spectramr_io.gpu_volume.degrade_volume, which picks the device path"
            )));
        }
    }
    no_overlap(py, x, out)?;
    let shape = shape_of(x)?;
    let shape: [usize; 5] = shape.as_slice().try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "x must be 5-D (B, C, D, H, W), got shape {shape:?}"
        ))
    })?;
    if shape_of(out)? != shape {
        return Err(PyValueError::new_err("out must have the shape of x"));
    }
    let geom = geometry_of(geometry)?;
    let (opts, draws, inputs) = (opts_of(options)?, draws_of(draws)?, inputs_of(inputs)?);
    let call = VolumeCall {
        name: axis,
        shape,
        theta,
        master_seed,
        threads: threads_of(threads)?,
        geometry: &geom,
    };
    let (dx, dy) = (dtype_name("x", x)?, dtype_name("out", out)?);
    if dx != dy {
        return Err(PyTypeError::new_err(format!("out is {dy}, x is {dx}")));
    }
    match dx.as_str() {
        "complex64" => {
            let xr: PyReadonlyArrayDyn<'_, Complex<f32>> = x.extract()?;
            let mut ow: PyReadwriteArrayDyn<'_, Complex<f32>> = out.extract()?;
            let (s, d) = (
                super::c_slice("x", &xr)?,
                super::c_slice_mut("out", &mut ow)?,
            );
            py.detach(|| {
                volume::apply_volume(
                    &call,
                    Data::Complex(s),
                    DataMut::Complex(d),
                    &opts,
                    &draws,
                    &inputs,
                )
            })
        }
        "float32" => {
            let xr: PyReadonlyArrayDyn<'_, f32> = x.extract()?;
            let mut ow: PyReadwriteArrayDyn<'_, f32> = out.extract()?;
            let (s, d) = (
                super::c_slice("x", &xr)?,
                super::c_slice_mut("out", &mut ow)?,
            );
            py.detach(|| {
                volume::apply_volume(
                    &call,
                    Data::Real(s),
                    DataMut::Real(d),
                    &opts,
                    &draws,
                    &inputs,
                )
            })
        }
        other => {
            return Err(PyTypeError::new_err(format!(
                "degrade_volume_into takes complex64 or float32, got {other}"
            )));
        }
    }
    .map_err(err)
}

/// The registry axes with a ported volume realisation, and those the owner has that are not ported.
#[pyfunction]
fn degrade_volume_table() -> (Vec<&'static str>, Vec<&'static str>) {
    (volume::ported(), volume::not_ported())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(degrade_volume_into, m)?)?;
    m.add_function(wrap_pyfunction!(degrade_volume_table, m)?)
}
