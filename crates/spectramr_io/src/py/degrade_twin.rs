//! Python binding of one planned twin call (`degrade::apply_plan`): `degrade_twin_into(x, out,
//! stages, levels, master_seed, draws, threads, side_outputs)`. `x` and `out` are the canonical `(slices, C, PE,
//! RO)` complex64 image, `stages` the `(name, effective corruption factor)` pairs in the twin's
//! order and `levels` the twin's levels (`degrade/twin_plan.rs`). `master_seed=None` is an unscoped
//! call: a native draw raises, injected `draws` run. With `side_outputs=True` it returns a dict of the twin's `last_*` arrays
//! (None for a stage that did not fire). The GIL is released around the kernel.

use super::super::degrade::markers::MarkerSpec;
use super::super::degrade::{self, TwinPlan};
use super::degrade::{draws_of, opts_of};
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
#[pyo3(signature = (x, out, stages, levels, master_seed, draws=None, threads=None, side_outputs=false, markers=None, coil_sensitivities=None))]
#[allow(clippy::too_many_arguments)]
fn degrade_twin_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    stages: Vec<(String, f64)>,
    levels: &Bound<'_, PyDict>,
    master_seed: Option<i128>,
    draws: Option<&Bound<'_, PyDict>>,
    threads: Option<usize>,
    side_outputs: bool,
    markers: Option<&Bound<'_, PyDict>>,
    coil_sensitivities: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Py<PyDict>>> {
    no_overlap(py, x, out)?;
    let shape = shape_of(x)?;
    let shape: [usize; 4] = shape.as_slice().try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "x must be 4-D (slices, C, PE, RO), got shape {shape:?}"
        ))
    })?;
    if shape_of(out)? != shape {
        return Err(PyValueError::new_err("out must have the shape of x"));
    }
    for (name, a) in [("x", x), ("out", out)] {
        let d = dtype_name(name, a)?;
        if d != "complex64" {
            return Err(PyTypeError::new_err(format!(
                "degrade_twin_into takes complex64, {name} is {d}"
            )));
        }
    }
    let plan = TwinPlan {
        stages,
        levels: opts_of(Some(levels))?,
    };
    let draws = draws_of(draws)?;
    let threads = threads_of(threads)?;
    let xr: PyReadonlyArrayDyn<'_, Complex<f32>> = x.extract()?;
    let mut ow: PyReadwriteArrayDyn<'_, Complex<f32>> = out.extract()?;
    let (s, d) = (
        super::c_slice("x", &xr)?,
        super::c_slice_mut("out", &mut ow)?,
    );
    let mut side = if side_outputs {
        degrade::TwinSide::wanted()
    } else {
        degrade::TwinSide::default()
    };
    if let Some(m) = markers {
        side.markers = Some((marker_spec(m)?, coil_of(coil_sensitivities, shape)?));
    } else if coil_sensitivities.is_some() {
        return Err(PyValueError::new_err(
            "coil_sensitivities is read only with markers (degradation_only=False)",
        ));
    }
    py.detach(|| {
        degrade::apply_plan_side(shape, &plan, master_seed, threads, s, d, &draws, &mut side)
    })
    .map_err(err)?;
    if !side_outputs && markers.is_none() {
        return Ok(None);
    }
    let out = PyDict::new(py);
    if let (Some(e), Some(jc)) = (side.prior, side.joint_clean) {
        let [pb, pc] = e.prior_bc;
        let (h, w) = (shape[2], shape[3]);
        out.set_item(
            "marker_prior",
            PyArray1::from_vec(py, e.prior).reshape([pb, pc, h, w])?,
        )?;
        out.set_item("joint_clean", PyArray1::from_vec(py, jc).reshape(shape)?)?;
    }
    let field = |v: Vec<f32>| -> PyResult<Py<PyAny>> {
        let a = PyArray1::from_vec(py, v).reshape([shape[0], shape[2], shape[3]])?;
        Ok(a.into_any().unbind())
    };
    let (hz, pe) = side.b0;
    let (b0, pe) = if side.b0_fired {
        (Some(field(hz)?), Some(field(pe)?))
    } else {
        (None, None)
    };
    let mask = match side.mask {
        Some(m) => Some(
            PyArray1::from_vec(py, m)
                .reshape([1, 1, shape[2], 1])?
                .into_any()
                .unbind(),
        ),
        None => None,
    };
    out.set_item("last_b0_field", b0)?;
    out.set_item("last_pe_shift_field", pe)?;
    out.set_item("last_undersampling_mask", mask)?;
    out.set_item("last_elastic_displacement_px", py.None())?;
    Ok(Some(out.unbind()))
}

const MARKER_KEYS: [&str; 6] = [
    "marker_type",
    "corner_offset",
    "sigma",
    "arm_length",
    "arm_width",
    "per_channel_marker_prior",
];

fn marker_spec(d: &Bound<'_, PyDict>) -> PyResult<MarkerSpec> {
    if let Some((k, _)) = d.iter().find(|(k, _)| {
        k.extract::<String>()
            .is_ok_and(|k| !MARKER_KEYS.contains(&k.as_str()))
    }) {
        return Err(PyTypeError::new_err(format!(
            "markers has no field {k}; fields: {MARKER_KEYS:?}"
        )));
    }
    let get = |k: &str| d.get_item(k).ok().flatten().filter(|v| !v.is_none());
    let kind: String = get("marker_type").map_or(Ok("gaussian".into()), |v| v.extract())?;
    Ok(MarkerSpec {
        kind: MarkerSpec::kind_of(&kind).map_err(err)?,
        corner_offset: get("corner_offset").map_or(Ok(0.8), |v| v.extract())?,
        sigma: get("sigma").map_or(Ok(0.03), |v| v.extract())?,
        arm_length: get("arm_length").map_or(Ok(0.06), |v| v.extract())?,
        arm_width: get("arm_width").map(|v| v.extract()).transpose()?,
        per_channel_prior: get("per_channel_marker_prior").map_or(Ok(false), |v| v.extract())?,
    })
}

/// The coil maps `(Bc, C, H, W)`, `Bc` 1 or the batch, copied once for the call.
fn coil_of(
    a: Option<&Bound<'_, PyAny>>,
    shape: [usize; 4],
) -> PyResult<Option<(Vec<Complex<f32>>, usize)>> {
    let Some(a) = a.filter(|a| !a.is_none()) else {
        return Ok(None);
    };
    let sh = shape_of(a)?;
    if sh.len() != 4 || sh[1..] != shape[1..] || (sh[0] != 1 && sh[0] != shape[0]) {
        return Err(PyValueError::new_err(format!(
            "coil_sensitivities must be (1 or {}, {}, {}, {}), got {sh:?}",
            shape[0], shape[1], shape[2], shape[3]
        )));
    }
    let d = dtype_name("coil_sensitivities", a)?;
    if d != "complex64" {
        return Err(PyTypeError::new_err(format!(
            "coil_sensitivities must be complex64, got {d}"
        )));
    }
    let r: PyReadonlyArrayDyn<'_, Complex<f32>> = a.extract()?;
    Ok(Some((
        super::c_slice("coil_sensitivities", &r)?.to_vec(),
        sh[0],
    )))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(degrade_twin_into, m)?)
}
