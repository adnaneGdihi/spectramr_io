//! Python bindings of `pulseq`: a parsed sequence with its timeline, and the spin-echo writer.

use super::super::pulseq::{
    Axis, Sequence, SpinEchoProtocol, Timeline, gradients, read, timeline, write_spin_echo,
};
use super::plane::err;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

#[pyclass(name = "PulseqSeq", frozen)]
pub(super) struct PySeq {
    pub seq: Sequence,
    pub timeline: Timeline,
}

#[pymethods]
impl PySeq {
    #[getter]
    fn version(&self) -> (u64, u64, u64) {
        self.seq.version
    }

    #[getter]
    fn definitions(&self) -> std::collections::BTreeMap<String, String> {
        self.seq.definitions.clone()
    }

    #[getter]
    fn signature(&self) -> &'static str {
        self.seq.signature.name()
    }

    #[getter]
    fn md5(&self) -> &str {
        &self.seq.md5
    }

    #[getter]
    fn n_blocks(&self) -> usize {
        self.seq.blocks.len()
    }

    #[getter]
    fn duration_s(&self) -> f64 {
        self.seq.duration_s()
    }

    /// `(n, 3)` gradients in Hz/m at `start_s + i dt_s`.
    fn gradients<'py>(
        &self,
        py: Python<'py>,
        start_s: f64,
        dt_s: f64,
        n: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let g = py
            .detach(|| gradients(&self.seq, start_s, dt_s, n))
            .map_err(err)?;
        let flat = Array2::from_shape_vec((n, 3), g.into_flattened());
        Ok(flat.expect("three values per sample").into_pyarray(py))
    }

    /// The sequence with the gradients of the x, y and z axis times `gain`.
    fn scaled(&self, py: Python<'_>, gain: [f64; 3]) -> PyResult<PySeq> {
        if gain.iter().any(|g| !(g.is_finite() && *g > 0.0)) {
            return Err(PyValueError::new_err(format!(
                "a gain of the gradients must be positive, got {gain:?}"
            )));
        }
        py.detach(|| {
            let seq = self.seq.scaled(gain);
            let timeline = timeline(&seq)?;
            Ok(PySeq { seq, timeline })
        })
        .map_err(err)
    }

    /// One dict per ADC event in play order.
    fn events<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for a in &self.timeline.adcs {
            let e = &self.timeline.excitations[a.excitation];
            let d = PyDict::new(py);
            d.set_item("repetition", a.excitation)?;
            d.set_item("t_excitation_s", e.t_s)?;
            d.set_item("t_refocusing_s", e.tau_s.map(|t| e.t_s + t))?;
            d.set_item("te_s", a.te_s)?;
            d.set_item("tr_s", e.tr_s)?;
            d.set_item("flip_excitation_deg", e.flip_deg)?;
            d.set_item("flip_refocusing_deg", e.refocus_deg)?;
            let t: Vec<f64> = a.t_s.iter().map(|t| e.t_s + t).collect();
            d.set_item("sample_times_s", PyArray1::from_vec(py, t))?;
            let k = Array2::from_shape_fn((a.k.len(), 3), |(i, j)| a.k[i][j]);
            d.set_item("k", k.into_pyarray(py))?;
            d.set_item("b", a.b)?;
            let b = Array2::from_shape_fn((3, 3), |(i, j)| a.b_tensor[i][j]);
            d.set_item("b_tensor", b.into_pyarray(py))?;
            d.set_item("labels", a.labels.clone())?;
            out.append(d)?;
        }
        Ok(out)
    }
}

/// Parse a text `.seq` and compute its timeline.
#[pyfunction]
#[pyo3(signature = (data, ideal_spoiling=false))]
fn pulseq_read(py: Python<'_>, data: &Bound<'_, PyBytes>, ideal_spoiling: bool) -> PyResult<PySeq> {
    let bytes = data.as_bytes();
    py.detach(|| {
        let mut seq = read(bytes)?;
        seq.ideal_spoiling = ideal_spoiling;
        let timeline = timeline(&seq)?;
        Ok(PySeq { seq, timeline })
    })
    .map_err(err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn pulseq_write_spin_echo(
    py: Python<'_>,
    tr_ms: f64,
    te_ms: f64,
    matrix: (usize, usize),
    fov_mm: (f64, f64),
    slice_mm: f64,
    dwell_us: f64,
    lines: Vec<usize>,
    dummies: usize,
    b_value: f64,
    b_axis: &str,
    max_grad_mt_m: f64,
    max_slew_t_m_s: f64,
    pulse_ms: f64,
) -> PyResult<String> {
    let p = SpinEchoProtocol {
        tr_ms,
        te_ms,
        matrix,
        fov_mm,
        slice_mm,
        dwell_us,
        lines,
        dummies,
        b_value,
        b_axis: Axis::from_name(b_axis).map_err(err)?,
        max_grad_mt_m,
        max_slew_t_m_s,
        pulse_ms,
    };
    py.detach(|| write_spin_echo(&p)).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySeq>()?;
    m.add_function(wrap_pyfunction!(pulseq_read, m)?)?;
    m.add_function(wrap_pyfunction!(pulseq_write_spin_echo, m)?)
}
