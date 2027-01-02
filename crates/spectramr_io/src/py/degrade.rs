//! Python bindings of `degrade/`: `degrade_into` (the entry point), `degrade_seed`,
//! `degrade_table` and `degrade_twin_defaults`. `x` is the loader's canonical `(slices, C, PE, RO)`, complex64 or float32;
//! `out` has its shape and dtype and does not overlap it. The GIL is released around the kernel.

use super::super::core::meta::Meta;
use super::super::core::names::named;
#[cfg(feature = "parity")]
use super::super::degrade::Status;
use super::super::degrade::served::{Acq, served};
use super::super::degrade::{self, Call, Data, DataMut, Draws, Pool, Source};
use super::degrade_inputs::inputs_of;
use super::plane::{dtype_name, err, no_overlap, shape_of, threads_of};
use num_complex::Complex;
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyTuple};
#[cfg(feature = "parity")]
use std::collections::HashMap;

fn opt_of(name: &str, v: &Bound<'_, PyAny>) -> PyResult<Meta> {
    Ok(if v.is_none() {
        Meta::None
    } else if let Ok(s) = v.extract::<String>() {
        Meta::Str(s)
    } else if let Ok(b) = v.cast::<PyBool>() {
        Meta::Bool(b.is_true())
    } else if v.is_instance_of::<PyInt>()
        && let Ok(i) = v.extract::<i64>()
    {
        Meta::Int(i)
    } else if v.cast::<PyList>().is_ok() || v.cast::<PyTuple>().is_ok() {
        let items: Vec<Bound<'_, PyAny>> = v.extract()?;
        Meta::Tuple(
            items
                .iter()
                .map(|e| opt_of(name, e))
                .collect::<PyResult<_>>()?,
        )
    } else {
        Meta::Float(v.extract::<f64>().map_err(|_| {
            PyTypeError::new_err(format!(
                "option {name:?} must be a number, a string, a bool or None"
            ))
        })?)
    })
}

/// The axis kwargs of a call as the kernels read them: numbers, strings, bools, ints, lists and
/// `None`.
pub(super) fn opts_of(options: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<(String, Meta)>> {
    let mut opts = Vec::new();
    for (k, v) in options.into_iter().flat_map(|d| d.iter()) {
        let name = k.extract::<String>()?;
        opts.push((name.clone(), opt_of(&name, &v)?));
    }
    Ok(opts)
}

/// The owner's recorded draws by name, float32 and float64 apart.
pub(super) type NamedDraws = (Vec<(String, Vec<f32>)>, Vec<(String, Vec<f64>)>);

pub(super) fn named_draws_of(draws: Option<&Bound<'_, PyDict>>) -> PyResult<NamedDraws> {
    let (mut given, mut given64) = (Vec::new(), Vec::new());
    for (k, v) in draws.into_iter().flat_map(|d| d.iter()) {
        let name = k.extract::<String>()?;
        if let Ok(a) = v.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            given64.push((name, a.as_array().iter().copied().collect()));
            continue;
        }
        let a: PyReadonlyArrayDyn<'_, f32> = v.extract()?;
        given.push((name, a.as_array().iter().copied().collect()));
    }
    Ok((given, given64))
}

/// The owner's recorded draws by name: float32 arrays, or float64 for a float64 draw.
pub(super) fn draws_of(draws: Option<&Bound<'_, PyDict>>) -> PyResult<Draws> {
    let (given, given64) = named_draws_of(draws)?;
    Ok(Draws::new(given).with_f64(given64))
}

/// `(source, axis)` at severity `theta` on `x` into `out`, seeded from `master_seed` as the owner
/// seeds it. `options` are the axis kwargs (numbers, strings or `None`); `draws` maps a draw name
/// to the owner's recorded float32 values, or float64 for a float64 draw (parity); without it the draws come from the native
/// stream. `inputs` maps a kernel input (`voxel_mm`, `vessel_map`, `qmaps` as a dict of maps, ...)
/// to its array, numbers or `None` ([`degrade::inputs`]). `pool` (`"call"` or `"sample"`) is required by, and only accepted for, the
/// core-library ops that pool a statistic (`gaussian_noise`, `rician_noise`, `contrast`).
/// `master_seed=None` is an unscoped call: refused except by a twin stage whose draws are all
/// injected. `chain` names further twin stages to run with `axis` (twin_native only).
#[pyfunction]
#[pyo3(signature = (source, axis, x, out, theta, master_seed, options=None, draws=None, inputs=None, threads=None, pool=None, chain=None))]
#[allow(clippy::too_many_arguments)]
fn degrade_into(
    py: Python<'_>,
    source: &str,
    axis: &str,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    theta: f64,
    master_seed: Option<i128>,
    options: Option<&Bound<'_, PyDict>>,
    draws: Option<&Bound<'_, PyDict>>,
    inputs: Option<&Bound<'_, PyDict>>,
    threads: Option<usize>,
    pool: Option<&str>,
    chain: Option<Vec<String>>,
) -> PyResult<()> {
    let src = Source::parse(source).map_err(err)?;
    degrade::check_name(src, axis).map_err(err)?;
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
    let opts = opts_of(options)?;
    let draws = draws_of(draws)?;
    let inputs = inputs_of(inputs)?;
    let chain = chain.unwrap_or_default();
    let chain: Vec<&str> = chain.iter().map(String::as_str).collect();
    let call = Call {
        source: src,
        name: axis,
        shape,
        theta,
        master_seed,
        threads: threads_of(threads)?,
        chain: &chain,
        pool: match pool {
            None => None,
            Some(p) => Some(named(&Pool::NAMES, p).ok_or_else(|| {
                PyValueError::new_err(format!("pool must be 'call' or 'sample', got {p:?}"))
            })?),
        },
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
                degrade::apply(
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
                degrade::apply(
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
                "degrade_into takes complex64 or float32, got {other}"
            )));
        }
    }
    .map_err(err)
}

/// The call seed `derive_seed(master, "degradation_axis", (scope,))` of `(source, axis)`.
#[pyfunction]
#[cfg(feature = "parity")]
fn degrade_seed(source: &str, axis: &str, master_seed: i128) -> PyResult<u64> {
    degrade::axis_seed(Source::parse(source).map_err(err)?, axis, master_seed).map_err(err)
}

/// Every `(source, axis, status)`, status `"ported"` or `"refused"`.
#[pyfunction]
#[cfg(feature = "parity")]
fn degrade_table() -> Vec<(&'static str, &'static str, String)> {
    [Source::Registry, Source::Core, Source::Twin]
        .into_iter()
        .flat_map(|s| {
            degrade::names(s).into_iter().map(move |n| {
                let st = match degrade::status(s, n) {
                    Some(Status::Ported) => "ported".to_owned(),
                    Some(Status::Refused) => "refused".to_owned(),
                    None => unreachable!("names come from the table"),
                };
                (s.label(), n, st)
            })
        })
        .collect()
}

/// The plane's twin defaults: `(numbers, reprs, inert, owned)`, each keyed by the Python name it
/// mirrors (`twin_kwargs.rs`; a test compares them with the live twin).
#[pyfunction]
#[allow(clippy::type_complexity)]
#[cfg(feature = "parity")]
fn degrade_twin_defaults() -> (
    HashMap<&'static str, f64>,
    HashMap<&'static str, String>,
    Vec<&'static str>,
    Vec<&'static str>,
) {
    let d = degrade::twin_defaults();
    (
        d.numbers.into_iter().collect(),
        d.reprs.into_iter().collect(),
        d.inert,
        d.owned,
    )
}

/// `(source, axis, mode, options, inputs, requires)`.
type ServedRow = (
    &'static str,
    &'static str,
    Option<&'static str>,
    Vec<&'static str>,
    Vec<&'static str>,
    Vec<&'static str>,
);

/// Every axis of every source, one row per mode that serves it, in the tables' order; an axis no
/// mode serves keeps one row whose mode is None.
#[pyfunction]
fn degrade_served() -> Vec<ServedRow> {
    let mut out = Vec::new();
    for source in [Source::Registry, Source::Core, Source::Twin] {
        for name in degrade::names(source) {
            let label = source.label();
            let before = out.len();
            for acq in Acq::ALL {
                if let Some(s) = served(source, name, acq) {
                    let mode = Some(acq.name());
                    out.push((label, name, mode, s.options, s.inputs, s.requires));
                }
            }
            if out.len() == before {
                out.push((label, name, None, Vec::new(), Vec::new(), Vec::new()));
            }
        }
    }
    out
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(degrade_served, m)?)?;
    m.add_function(wrap_pyfunction!(degrade_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(degrade_seed, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(degrade_twin_defaults, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(degrade_table, m)?)?;
    Ok(())
}
