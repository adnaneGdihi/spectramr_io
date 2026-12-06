//! `map_into`: one elementwise pass of `kernels::norm::map` steps over a float32 or float64 array
//! (`NormalizeTransform`'s `(x - mean) / std`, in the array's precision as torch's scalar ops).
//! GIL released; `out` has `x`'s dtype and does not overlap it.

use super::super::kernels::norm::map::{self, Step};
use super::plane::{dispatch, dtype_name, err, no_overlap, threads_of, with_io};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn steps(given: Vec<(String, f64)>) -> PyResult<Vec<Step>> {
    given
        .into_iter()
        .map(|(op, v)| {
            Ok(match op.as_str() {
                "sub" => Step::Sub(v),
                "div" => Step::Div(v),
                "mul" => Step::Mul(v),
                "add" => Step::Add(v),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "map step {other:?}; one of sub, div, mul, add"
                    )));
                }
            })
        })
        .collect()
}

/// `out = steps(x)` elementwise, each step rounded to the dtype.
#[pyfunction]
#[pyo3(signature = (x, out, ops, threads=None))]
fn map_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    ops: Vec<(String, f64)>,
    threads: Option<usize>,
) -> PyResult<()> {
    no_overlap(py, x, out)?;
    let t = threads_of(threads)?;
    let st = steps(ops)?;
    dispatch!(dtype_name("x", x)?, "map_into", |T| with_io!(T, x, out, |s, d, _shape| {
        py.detach(|| map::apply(s, d, &st, t)).map_err(err)
    }), [f32 => "float32", f64 => "float64"])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(map_into, m)?)
}
