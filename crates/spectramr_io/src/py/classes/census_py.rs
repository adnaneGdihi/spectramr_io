//! `plane_stage_census`: the stage census (`transforms::census`) from Python, one dict per
//! (row, shape) with the median/min/IQR in milliseconds and the image bytes in and out, or the
//! reason the row has no timing. Fixtures map a kind to `{"options": {...}, "shapes": [...]}`.
//! The GIL is released for the timed work.

use super::super::super::transforms::census::{self, Fixture};
use super::meta_py::meta_in;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn fixture(kind: &str, v: &Bound<'_, PyAny>) -> PyResult<Fixture> {
    let d = v.cast::<PyDict>()?;
    let mut f = Fixture::default();
    if let Some(o) = d.get_item("options")? {
        for (k, x) in o.cast::<PyDict>()?.iter() {
            let k: String = k.extract()?;
            let m = meta_in(&x, false)?.ok_or_else(|| {
                PyTypeError::new_err(format!("{kind} option {k}: not a plane value"))
            })?;
            f.options.push((k, m));
        }
    }
    if let Some(s) = d.get_item("shapes")? {
        f.shapes = s.extract()?;
    }
    Ok(f)
}

/// Times every stage-table row (or those in `only`) on its fixture's shapes at `threads`.
#[pyfunction]
#[pyo3(signature = (fixtures, threads=1, warmup=2, reps=7, only=None))]
fn plane_stage_census<'py>(
    py: Python<'py>,
    fixtures: &Bound<'py, PyDict>,
    threads: usize,
    warmup: usize,
    reps: usize,
    only: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyList>> {
    let mut fx = Vec::with_capacity(fixtures.len());
    for (k, v) in fixtures.iter() {
        let k: String = k.extract()?;
        let f = fixture(&k, &v)?;
        fx.push((k, f));
    }
    let rows = py.detach(|| census::census(&fx, only.as_deref(), threads, warmup, reps));
    let out = PyList::empty(py);
    for t in rows {
        let d = PyDict::new(py);
        d.set_item("kind", t.kind)?;
        d.set_item("shape", &t.shape)?;
        match t.result {
            Ok(m) => {
                d.set_item("ms", 1e3 * m.median)?;
                d.set_item("min_ms", 1e3 * m.min)?;
                d.set_item("iqr_ms", 1e3 * m.iqr)?;
                d.set_item("bytes_in", m.bytes_in)?;
                d.set_item("bytes_out", m.bytes_out)?;
            }
            Err(e) => d.set_item("reason", e)?,
        }
        out.append(d)?;
    }
    Ok(out)
}

/// The census shape names and the table's row names, in table order.
#[pyfunction]
fn plane_stage_census_rows() -> (Vec<&'static str>, Vec<&'static str>) {
    let rows = super::super::super::transforms::stage_kinds::STAGES;
    (
        census::SHAPES.to_vec(),
        rows.iter().map(|r| r.name).collect(),
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_stage_census_rows, m)?)?;
    m.add_function(wrap_pyfunction!(plane_stage_census, m)?)
}
