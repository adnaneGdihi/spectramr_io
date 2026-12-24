//! Bindings of the reconstruction solvers (their metadata is `solver_table.rs`): the checks of a call and the host
//! solve. `spectramr_io.solvers` shapes the arrays; every refusal is the core's.

use super::degrade::opts_of;
use super::plane::{err, no_overlap, threads_of};
use super::solver_table::{sided, value};
use super::{c_slice, c_slice_mut};
use crate::solvers::check::{Seen, Shape, hard, quality, sampling, solver};
use crate::solvers::measure::{Lines, lines};
use crate::solvers::meta::{Input, MapView};
use crate::solvers::methods::STATS;
use crate::solvers::params::Params;
use crate::solvers::run_cpu::{Data, Slices, solve};
use crate::solvers::space::{Coils, Given, Grid, Lead, Status};
use num_complex::Complex;
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// A call's shapes: `dims` is (items, frames, sets, coils, h, w), `maps` and `mask` the leading
/// (items, frames) of each (`maps` `None` without maps), `inputs` the names of the other inputs,
/// `axes` the extents of the coupled axes, `arrays` the method's own arrays with their dims and
/// `values` the numbers of those it reads on the host.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub(super) struct Call {
    dims: [usize; 6],
    maps: Option<(usize, usize)>,
    mask: (usize, usize),
    inputs: Vec<String>,
    axes: Vec<usize>,
    arrays: Vec<(String, Vec<usize>)>,
    values: Vec<(String, Vec<f32>)>,
}

const INPUTS: &[Input] = &[
    Input::Mask,
    Input::Weights,
    Input::ReferenceImage,
    Input::InitialImage,
    Input::Adjoint,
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
            axes: self.axes.clone(),
            arrays: self.arrays.clone(),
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
    Ok((shape, p.with_host(call.values.clone())))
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

/// The outputs of a checked call: name, whether it is delivered as float32, and the dims of one
/// item.
#[pyfunction]
#[pyo3(signature = (name, call, params=None))]
fn solver_outputs(
    name: &str,
    call: Call,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<(&'static str, bool, Vec<usize>)>> {
    let m = solver(name).map_err(err)?;
    let (shape, p) = checked(name, &call, params)?;
    let dims = m.output_dims(&shape, &p).map_err(err)?;
    Ok((m.listed(&p).zip(dims))
        .map(|(o, d)| (o.name, o.real, d))
        .collect())
}

/// A measured requirement: name, value, side of the limit, limit, met.
type Found = (&'static str, f64, &'static str, f64, bool);

/// The plane dim (-1 or -2) along which the lines of an `(planes, h, w)` line mask are counted, else
/// `None`.
#[pyfunction]
fn solver_mask_lines(mask: PyReadonlyArrayDyn<'_, f32>) -> PyResult<Option<i32>> {
    let [_, h, w] = mask.shape()[..] else {
        return Err(PyValueError::new_err("the mask must be (planes, h, w)"));
    };
    Ok(lines(c_slice("mask", &mask)?, (h, w)).map(|l| match l {
        Lines::AlongW => -1,
        Lines::AlongH => -2,
    }))
}

/// Holds the `(planes, h, w)` mask and weights of a checked call against `name`: refuses a mask
/// that is not 0 and 1 and weights below 0, and returns what each quality requirement measures,
/// NaN where it says nothing. `maps` are the call's, or some points along the lines of a line
/// mask. `strict` raises on the first one not met.
#[pyfunction]
#[pyo3(signature = (name, call, mask, weights=None, maps=None, params=None, strict=false))]
#[allow(clippy::too_many_arguments)]
fn solver_quality(
    py: Python<'_>,
    name: &str,
    call: Call,
    mask: PyReadonlyArrayDyn<'_, f32>,
    weights: Option<PyReadonlyArrayDyn<'_, f32>>,
    maps: Option<C64Array<'_>>,
    params: Option<&Bound<'_, PyDict>>,
    strict: bool,
) -> PyResult<Vec<Found>> {
    let m = solver(name).map_err(err)?;
    let (shape, p) = checked(name, &call, params)?;
    let c = shape.coils;
    let maps = match &maps {
        None => None,
        Some(a) => {
            let [.., h, w] = a.shape()[..] else {
                return Err(PyValueError::new_err("the maps must end in (h, w)"));
            };
            let view = MapView {
                data: c_slice("maps", a)?,
                frames: c.maps.frames,
                sets: c.sets,
                plane: (h, w),
            };
            let len = c.maps.items * c.maps.frames * c.sets * c.coils * h * w;
            if view.data.len() != len {
                return Err(PyValueError::new_err(format!(
                    "maps of {} elements, the call's shape needs {len}",
                    view.data.len()
                )));
            }
            Some((view, c.maps.items))
        }
    };
    let seen = Seen {
        mask: c_slice("mask", &mask)?,
        weights: weights
            .as_ref()
            .map(|w| c_slice("weights", w))
            .transpose()?,
        lead: shape.mask,
        // Samples off the grid are planes of one row.
        plane: shape.samples(m).map_or((c.grid.h, c.grid.w), |m| (1, m)),
        coils: c.coils,
        maps,
        arrays: &shape.arrays,
    };
    let q = py
        .detach(|| {
            sampling(m, seen.mask, seen.weights, seen.lead.items)?;
            quality(m, &seen, &p, strict)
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

pub(super) type C64Array<'py> = PyReadonlyArrayDyn<'py, Complex<f32>>;

/// One of a method's own arrays.
#[derive(FromPyObject)]
enum Own<'py> {
    Complex(C64Array<'py>),
    Real(PyReadonlyArrayDyn<'py, f32>),
}

/// Solves `name` on the host into the complex64 `outputs`, in the order of `solver_outputs`, and
/// the `(rows, items)` record `stats`; `data` is k-space, or `A^H y` when `call` has the input
/// `adjoint`, and `arrays` are in the order of `call`'s.
#[pyfunction]
#[pyo3(signature = (name, call, data, mask, outputs, stats, maps=None, x_init=None, x_ref=None, arrays=vec![], params=None, threads=None))]
#[allow(clippy::too_many_arguments)]
fn solver_solve_into(
    py: Python<'_>,
    name: &str,
    call: Call,
    data: &Bound<'_, PyAny>,
    mask: PyReadonlyArrayDyn<'_, f32>,
    outputs: Vec<Bound<'_, PyAny>>,
    mut stats: PyReadwriteArrayDyn<'_, f64>,
    maps: Option<C64Array<'_>>,
    x_init: Option<C64Array<'_>>,
    x_ref: Option<C64Array<'_>>,
    arrays: Vec<Own<'_>>,
    params: Option<&Bound<'_, PyDict>>,
    threads: Option<usize>,
) -> PyResult<()> {
    for x in &outputs {
        no_overlap(py, data, x)?;
    }
    let (shape, p) = checked(name, &call, params)?;
    let t = threads_of(threads)?;
    let y: C64Array<'_> = data.extract()?;
    let mut held = outputs
        .iter()
        .map(|x| x.extract::<PyReadwriteArrayDyn<'_, Complex<f32>>>())
        .collect::<PyResult<Vec<_>>>()?;
    let slices = Slices {
        y: if shape.inputs.contains(&Input::Adjoint) {
            Given::Adjoint(c_slice("adjoint", &y)?)
        } else {
            Given::Kspace(c_slice("kspace", &y)?)
        },
        maps: maps.as_ref().map(|a| c_slice("maps", a)).transpose()?,
        mask: c_slice("mask", &mask)?,
        x_init: x_init.as_ref().map(|a| c_slice("x_init", a)).transpose()?,
        x_ref: x_ref.as_ref().map(|a| c_slice("x_ref", a)).transpose()?,
        arrays: arrays
            .iter()
            .map(|a| {
                Ok(match a {
                    Own::Complex(a) => Data::Complex(c_slice("arrays", a)?),
                    Own::Real(a) => Data::Real(c_slice("arrays", a)?),
                })
            })
            .collect::<PyResult<_>>()?,
    };
    let out = (held.iter_mut())
        .map(|x| c_slice_mut("outputs", x))
        .collect::<PyResult<Vec<_>>>()?;
    let record = c_slice_mut("stats", &mut stats)?;
    let r = (py.detach(|| solve(name, &shape, &p, &slices, out, t))).map_err(err)?;
    if r.len() != record.len() {
        return Err(PyValueError::new_err(format!(
            "stats holds {} values, the solve reports {}",
            record.len(),
            r.len()
        )));
    }
    record.copy_from_slice(&r);
    Ok(())
}

/// The status names by their code in the `status` row of a record.
#[pyfunction]
fn solver_statuses() -> Vec<&'static str> {
    Status::NAMES.to_vec()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(super::solver_table::solver_table, m)?)?;
    m.add_function(wrap_pyfunction!(solver_check, m)?)?;
    m.add_function(wrap_pyfunction!(solver_outputs, m)?)?;
    m.add_function(wrap_pyfunction!(solver_mask_lines, m)?)?;
    m.add_function(wrap_pyfunction!(solver_quality, m)?)?;
    m.add_function(wrap_pyfunction!(super::solver_table::kspace_window, m)?)?;
    m.add_function(wrap_pyfunction!(solver_stats, m)?)?;
    m.add_function(wrap_pyfunction!(solver_statuses, m)?)?;
    m.add_function(wrap_pyfunction!(solver_solve_into, m)?)
}
