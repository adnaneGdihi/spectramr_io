//! Bindings of the reconstruction solvers: the metadata table, the checks of a call and the host
//! solve. `spectramr_io.solvers` shapes the arrays; every refusal is the core's.

use super::degrade::opts_of;
use super::plane::{err, no_overlap, threads_of};
use super::{c_slice, c_slice_mut};
use crate::core::meta::Meta;
use crate::sample::args::Ty;
use crate::solvers::check::{Shape, hard, quality, sampling, solver};
use crate::solvers::meta::{Input, Limit, SolverMeta};
use crate::solvers::methods::{STATS, solvers};
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::run_cpu::{Slices, solve};
use crate::solvers::space::{Coils, Grid, Lead};
use num_complex::Complex;
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::conversion::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// A call's shapes: `dims` is (items, frames, sets, coils, h, w), `maps` and `mask` the leading
/// (items, frames) of each (`maps` `None` without maps), `inputs` the names of the other inputs.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub(super) struct Call {
    dims: [usize; 6],
    maps: Option<(usize, usize)>,
    mask: (usize, usize),
    inputs: Vec<String>,
}

const INPUTS: &[Input] = &[
    Input::Mask,
    Input::Weights,
    Input::ReferenceImage,
    Input::InitialImage,
];

impl Call {
    pub(super) fn shape(&self) -> PyResult<Shape> {
        let [items, frames, sets, coils, h, w] = self.dims;
        let lead = |(items, frames)| Lead { items, frames };
        let input = |n: &String| {
            (INPUTS.iter().copied().find(|i| i.name() == n))
                .ok_or_else(|| PyValueError::new_err(format!("unknown solver input {n:?}")))
        };
        Ok(Shape {
            coils: Coils {
                grid: Grid {
                    items,
                    frames,
                    h,
                    w,
                },
                sets,
                coils,
                maps: lead(self.maps.unwrap_or((1, 1))),
            },
            mask: lead(self.mask),
            maps: self.maps.is_some(),
            inputs: self.inputs.iter().map(input).collect::<PyResult<_>>()?,
        })
    }
}

/// The checked shape and parameters of a call.
pub(super) fn checked(
    name: &str,
    call: &Call,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<(Shape, Params)> {
    let shape = call.shape()?;
    let p = hard(solver(name).map_err(err)?, &shape, &opts_of(params)?).map_err(err)?;
    Ok((shape, p))
}

fn value<'py>(py: Python<'py>, v: &Meta) -> PyResult<Bound<'py, PyAny>> {
    match v {
        Meta::Int(v) => v.into_bound_py_any(py),
        Meta::Float(v) => v.into_bound_py_any(py),
        Meta::Bool(v) => v.into_bound_py_any(py),
        Meta::Str(v) => v.into_bound_py_any(py),
        Meta::None => Ok(py.None().into_bound(py)),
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

fn sided(l: Limit) -> (&'static str, f64) {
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
        ("extra_axis", m.extra_axis.name()),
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
    d.set_item("required", names(m.required))?;
    d.set_item("optional", names(m.optional))?;
    let q: Vec<_> = (m.quality.iter())
        .map(|q| {
            let (side, v) = sided(q.limit);
            (q.name, side, v, q.on_fail.name())
        })
        .collect();
    d.set_item("quality", q)?;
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
#[pyfunction]
fn solver_table(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let rows = solvers()
        .map(|m| row(py, m))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, rows)
}

/// The resolved parameters of a call that meets every hard requirement of `name`; raises naming
/// the method and the requirement otherwise.
#[pyfunction]
#[pyo3(signature = (name, call, params=None))]
fn solver_check<'py>(
    py: Python<'py>,
    name: &str,
    call: Call,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (_, p) = checked(name, &call, params)?;
    let d = PyDict::new(py);
    for (k, v) in p.iter() {
        d.set_item(k, value(py, v)?)?;
    }
    Ok(d)
}

/// A measured requirement: name, value, side of the limit, limit, met.
type Found = (&'static str, f64, &'static str, f64, bool);

/// Holds the `(planes, h, w)` mask and weights of a checked call against `name`: refuses a mask
/// that is not 0 and 1 and weights below 0, and returns what each quality requirement measures.
/// `strict` raises on the first one not met.
#[pyfunction]
#[pyo3(signature = (name, call, mask, weights=None, params=None, strict=false))]
fn solver_quality(
    py: Python<'_>,
    name: &str,
    call: Call,
    mask: PyReadonlyArrayDyn<'_, f32>,
    weights: Option<PyReadonlyArrayDyn<'_, f32>>,
    params: Option<&Bound<'_, PyDict>>,
    strict: bool,
) -> PyResult<Vec<Found>> {
    let m = solver(name).map_err(err)?;
    let (shape, p) = checked(name, &call, params)?;
    let [_, h, w] = mask.shape()[..] else {
        return Err(PyValueError::new_err("the mask must be (planes, h, w)"));
    };
    let values = c_slice("mask", &mask)?;
    let weights = weights
        .as_ref()
        .map(|w| c_slice("weights", w))
        .transpose()?;
    let q = py
        .detach(|| {
            sampling(m, values, weights)?;
            quality(m, values, ((h, w), shape.coils.coils), &p, strict)
        })
        .map_err(err)?;
    Ok((q.iter())
        .map(|q| {
            let (side, limit) = sided(q.limit);
            (q.name, q.value, side, limit, q.ok())
        })
        .collect())
}

/// The names of the rows of a solve's float64 `(rows, items)` record.
#[pyfunction]
fn solver_stats() -> Vec<&'static str> {
    STATS.to_vec()
}

type C64Array<'py> = PyReadonlyArrayDyn<'py, Complex<f32>>;

/// Solves `name` on the host into the complex64 image `x` and the `(rows, items)` record `stats`.
#[pyfunction]
#[pyo3(signature = (name, call, kspace, mask, x, stats, maps=None, x_init=None, x_ref=None, params=None, threads=None))]
#[allow(clippy::too_many_arguments)]
fn solver_solve_into(
    py: Python<'_>,
    name: &str,
    call: Call,
    kspace: &Bound<'_, PyAny>,
    mask: PyReadonlyArrayDyn<'_, f32>,
    x: &Bound<'_, PyAny>,
    mut stats: PyReadwriteArrayDyn<'_, f64>,
    maps: Option<C64Array<'_>>,
    x_init: Option<C64Array<'_>>,
    x_ref: Option<C64Array<'_>>,
    params: Option<&Bound<'_, PyDict>>,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, kspace, x)?;
    let (shape, p) = checked(name, &call, params)?;
    let t = threads_of(threads)?;
    let y: C64Array<'_> = kspace.extract()?;
    let mut x: PyReadwriteArrayDyn<'_, Complex<f32>> = x.extract()?;
    let slices = Slices {
        y: c_slice("kspace", &y)?,
        maps: maps.as_ref().map(|a| c_slice("maps", a)).transpose()?,
        mask: c_slice("mask", &mask)?,
        x_init: x_init.as_ref().map(|a| c_slice("x_init", a)).transpose()?,
        x_ref: x_ref.as_ref().map(|a| c_slice("x_ref", a)).transpose()?,
    };
    let (x, out) = (c_slice_mut("x", &mut x)?, c_slice_mut("stats", &mut stats)?);
    let r = (py.detach(|| solve(name, &shape, &p, &slices, x, t))).map_err(err)?;
    if r.len() != out.len() {
        return Err(PyValueError::new_err(format!(
            "stats holds {} values, the solve reports {}",
            out.len(),
            r.len()
        )));
    }
    out.copy_from_slice(&r);
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solver_table, m)?)?;
    m.add_function(wrap_pyfunction!(solver_check, m)?)?;
    m.add_function(wrap_pyfunction!(solver_quality, m)?)?;
    m.add_function(wrap_pyfunction!(solver_stats, m)?)?;
    m.add_function(wrap_pyfunction!(solver_solve_into, m)?)
}
