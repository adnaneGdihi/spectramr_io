//! The state graph of a planned sequence as tables, for a player that carries the states itself
//! (`spin_engine.py`).

use super::sequence::PySequencePlan;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Dicts<'py> = Vec<Bound<'py, PyDict>>;

fn rows<'py, const N: usize>(py: Python<'py>, v: &[[f64; N]]) -> Bound<'py, PyAny> {
    Array2::from_shape_fn((v.len(), N), |(i, j)| v[i][j])
        .into_pyarray(py)
        .into_any()
}

/// `(periods, readouts)` of `plan`. A period holds its pulse (`flip_deg`, `phase_rad`), the `excitation`
/// it follows, its length `dt_s`, `spoiled`, the moments `q` and `m1` (`int q dt`), the gradient's
/// `nodes` `[seconds, gx, gy, gz]` (Hz/m) in time order, and the graph: `keys` `[kx, ky, kz, tau]` of its
/// states, `routes` `[source, slot, target, slot]` (slots F_K, F_-K, Z_K) with their weighting `b` and
/// `bt` (s/mm^2). A readout holds its `period`, `phase_rad`, `t_s`, `q`, and what it
/// `sees`: `[state, slot]`, with `k`, `tau`, `own` (that in the object's frame), `b` and `bt` up to its middle.
#[pyfunction]
fn sequence_states<'py>(
    py: Python<'py>,
    plan: &Bound<'py, PySequencePlan>,
) -> PyResult<(Dicts<'py>, Dicts<'py>)> {
    let (p, g) = (&plan.get().program, &plan.get().graph);
    let periods = p
        .periods
        .iter()
        .zip(&g.routes)
        .zip(&g.keys)
        .map(|((v, routes), keys)| {
            let d = PyDict::new(py);
            d.set_item("flip_deg", v.flip_deg)?;
            d.set_item("phase_rad", v.phase_rad)?;
            d.set_item("excitation", v.excitation)?;
            d.set_item("dt_s", v.dt_s)?;
            d.set_item("spoiled", v.spoiled)?;
            d.set_item("q", v.q)?;
            d.set_item("m1", v.m1)?;
            d.set_item("nodes", rows(py, &v.nodes))?;
            d.set_item("keys", rows(py, keys))?;
            let table = Array2::from_shape_fn((routes.len(), 4), |(i, j)| {
                let r = &routes[i];
                [
                    i64::from(r.src),
                    i64::from(r.from),
                    i64::from(r.dst),
                    i64::from(r.to),
                ][j]
            });
            d.set_item("routes", table.into_pyarray(py))?;
            let b = routes.iter().map(|r| f64::from(r.b)).collect();
            d.set_item("b", PyArray1::from_vec(py, b))?;
            let bt: Vec<[f64; 6]> = routes.iter().map(|r| r.bt.map(f64::from)).collect();
            d.set_item("bt", rows(py, &bt))?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let readouts = p
        .readouts
        .iter()
        .zip(&g.seen)
        .map(|(r, seen)| {
            let d = PyDict::new(py);
            d.set_item("period", r.period)?;
            d.set_item("phase_rad", r.phase_rad)?;
            d.set_item("t_s", PyArray1::from_vec(py, r.t_s.clone()))?;
            d.set_item("q", rows(py, &r.q))?;
            let sees = Array2::from_shape_fn((seen.len(), 2), |(i, j)| {
                [i64::from(seen[i].state), i64::from(seen[i].from)][j]
            });
            d.set_item("sees", sees.into_pyarray(py))?;
            d.set_item("k", rows(py, &seen.iter().map(|s| s.k).collect::<Vec<_>>()))?;
            d.set_item(
                "own",
                rows(py, &seen.iter().map(|s| s.own).collect::<Vec<_>>()),
            )?;
            let tau = seen.iter().map(|s| s.tau).collect();
            d.set_item("tau_s", PyArray1::from_vec(py, tau))?;
            let b = seen.iter().map(|s| s.b).collect();
            d.set_item("b", PyArray1::from_vec(py, b))?;
            d.set_item(
                "bt",
                rows(py, &seen.iter().map(|s| s.bt).collect::<Vec<_>>()),
            )?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((periods, readouts))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sequence_states, m)?)
}
