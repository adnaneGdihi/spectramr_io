//! The solvers' metadata as Python dicts.

use super::c_slice;
use crate::core::meta::Meta;
use crate::sample::args::Ty;
use crate::solvers::denoised::SOLVERS;
use crate::solvers::kspace::geometry::geometry;
use crate::solvers::meta::{Input, Limit, SolverMeta};
use crate::solvers::methods::solvers;
use crate::solvers::params::{Default, Must, ParamSpec};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::conversion::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub(super) fn value<'py>(py: Python<'py>, v: &Meta) -> PyResult<Bound<'py, PyAny>> {
    match v {
        Meta::Int(v) => v.into_bound_py_any(py),
        Meta::Float(v) => v.into_bound_py_any(py),
        Meta::Bool(v) => v.into_bound_py_any(py),
        Meta::Str(v) => v.into_bound_py_any(py),
        Meta::None => Ok(py.None().into_bound(py)),
        Meta::List(v) | Meta::Tuple(v) => {
            let items = v
                .iter()
                .map(|x| value(py, x))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, items)?.into_any())
        }
        v => Err(PyValueError::new_err(format!(
            "no solver parameter holds {v:?}"
        ))),
    }
}

fn param<'py>(py: Python<'py>, s: &ParamSpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let ty = match s.ty {
        Ty::Int => "int",
        Ty::Bool => "bool",
        Ty::Text => "str",
        Ty::Maybe(Ty::Bool) => "bool | None",
        Ty::Maybe(Ty::Int) => "int | None",
        Ty::Maybe(_) => "float | None",
        _ => "float",
    };
    d.set_item("type", ty)?;
    match s.default {
        Default::Required => d.set_item("required", true)?,
        v => d.set_item("default", value(py, &v.meta())?)?,
    }
    match s.must {
        Must::Any => {}
        Must::AtLeast(lo) => d.set_item("minimum", lo)?,
        Must::Above(lo) => d.set_item("above", lo)?,
        Must::Tolerance(lo) => d.set_item("zero_or", (lo, 1.0))?,
        Must::OneOf(names) => d.set_item("choices", names)?,
    }
    d.set_item("doc", s.doc)?;
    Ok(d)
}

fn dtype(real: bool) -> &'static str {
    if real { "float32" } else { "complex64" }
}

pub(super) fn sided(l: Limit) -> (&'static str, f64) {
    match l {
        Limit::AtMost(v) => ("<=", v),
        Limit::AtLeast(v) => (">=", v),
    }
}

fn row<'py>(py: Python<'py>, m: &SolverMeta) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in [
        ("name", m.name),
        ("doc", m.doc),
        ("citation", m.citation),
        ("family", m.family.name()),
        ("algorithm", m.algorithm.name),
        ("operator", m.operator),
        ("input_domain", m.input_domain.name()),
        ("solve_domain", m.solve_domain.name()),
        ("output_domain", m.output_domain.name()),
        ("dtype", "complex64"),
        ("trajectory", m.trajectory.name()),
        ("sampling", m.sampling.name()),
        ("accel_limit", m.accel_limit),
        ("task", m.task.name()),
        ("map_sets", m.map_sets.name()),
        ("convergence", m.convergence.name()),
    ] {
        d.set_item(k, v)?;
    }
    let names = |v: &[Input]| v.iter().map(|i| i.name()).collect::<Vec<_>>();
    let pairs: Vec<_> = (m.regularisers.iter())
        .map(|r| (r.g, r.transform))
        .collect();
    d.set_item("regularisers", pairs)?;
    d.set_item("tier", m.tier)?;
    let regimes: Vec<_> = m.workflows.iter().map(|w| w.name()).collect();
    d.set_item("workflows", regimes)?;
    d.set_item("coupled", m.coupled)?;
    d.set_item("signal_model", m.signal_model)?;
    d.set_item("needs_phase", m.needs_phase.name())?;
    d.set_item("magnitude_when", m.magnitude_when)?;
    d.set_item("voxelwise", m.voxelwise)?;
    let outputs: Vec<_> = m
        .outputs
        .iter()
        .map(|o| (o.name, dtype(o.real), o.unit))
        .collect();
    d.set_item("outputs", outputs)?;
    let arrays = PyDict::new(py);
    for a in m.arrays {
        let spec = PyDict::new(py);
        spec.set_item("dtype", dtype(a.real))?;
        spec.set_item("rank", a.rank)?;
        spec.set_item("unit", a.unit)?;
        spec.set_item("required", a.required)?;
        spec.set_item("per_item", a.per_item)?;
        spec.set_item("on_host", a.on_host)?;
        let shape: Vec<_> = a.shape.iter().map(|e| e.name()).collect();
        spec.set_item("shape", shape)?;
        spec.set_item("doc", a.doc)?;
        arrays.set_item(a.name, spec)?;
    }
    d.set_item("arrays", arrays)?;
    d.set_item("required", names(m.required))?;
    d.set_item("optional", names(m.optional))?;
    let q: Vec<_> = (m.quality.iter())
        .map(|q| {
            let (side, v) = sided(q.limit);
            (q.name, side, v, q.on_fail.name())
        })
        .collect();
    d.set_item("quality", q)?;
    let maps = m.quality.iter().any(|q| q.reads_maps);
    d.set_item("quality_reads_maps", maps)?;
    d.set_item("linear", m.linear)?;
    d.set_item("exact_prox", m.exact_prox)?;
    d.set_item("draws", m.draws)?;
    let params = PyDict::new(py);
    for s in m.specs() {
        params.set_item(s.name, param(py, s)?)?;
    }
    d.set_item("parameters", params)?;
    Ok(d)
}

/// The metadata of every solver, one dict each, in the table's order.
/// The `(window_h, window_w)` a calibrated method takes for each plane of `mask`, `(planes, h, w)`.
#[pyfunction]
pub(super) fn kspace_window(
    mask: PyReadonlyArrayDyn<'_, f32>,
    window_h: Option<usize>,
    window_w: Option<usize>,
) -> PyResult<Vec<(usize, usize)>> {
    let &[_, h, w] = mask.shape() else {
        return Err(PyValueError::new_err("mask must be (planes, h, w)"));
    };
    let of = |m| geometry(m, (h, w), (window_h, window_w)).window;
    Ok(c_slice("mask", &mask)?.chunks(h * w).map(of).collect())
}

#[pyfunction]
pub(super) fn solver_table(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let row = |m: &SolverMeta, denoiser: bool| {
        let d = row(py, m)?;
        d.set_item("denoiser", denoiser)?;
        Ok::<_, PyErr>(d)
    };
    let rows = (solvers().map(|m| row(m, false)))
        .chain(SOLVERS.iter().map(|m| row(m, true)))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, rows)
}
