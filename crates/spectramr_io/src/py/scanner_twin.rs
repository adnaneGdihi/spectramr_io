//! Python bindings of `kernels/scanner_twin`: the host plan (read by both backends), the coil
//! maps and the CPU scan.

use super::super::kernels::scanner_twin::{self as twin, Geometry, Method, Object, Plan};
use super::plane::{err, threads_of};
use super::pulseq::PySeq;
use super::{c_slice, c_slice_mut};
use num_complex::Complex;
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type C32 = Complex<f32>;

#[pyclass(name = "ScanPlan", frozen)]
pub(super) struct PyPlan {
    pub p: Plan,
}

#[pymethods]
impl PyPlan {
    /// The scalars and host tables the Python layer and the CUDA launchers need.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let p = &self.p;
        let d = PyDict::new(py);
        d.set_item("matrix", p.matrix)?;
        d.set_item("oversample", p.os)?;
        d.set_item("te_ms", p.te_s * 1e3)?;
        d.set_item("tr_ms", p.tr_s * 1e3)?;
        d.set_item("b_value", p.lines[p.reference][1])?;
        let b = Array2::from_shape_fn((3, 3), |(i, j)| p.b_tensor[i][j]);
        d.set_item("b_tensor", b.into_pyarray(py))?;
        d.set_item("noise_std", p.noise_std)?;
        d.set_item("reference_line", p.reference)?;
        let line_index: Vec<i64> = p.rows.clone();
        d.set_item("line_index", PyArray1::from_vec(py, line_index))?;
        d.set_item("passes", PyArray1::from_vec(py, p.passes.clone()))?;
        let reps = Array2::from_shape_fn((p.reps.len(), 4), |(i, j)| p.reps[i][j]);
        d.set_item("repetitions", reps.into_pyarray(py))?;
        let lines = Array2::from_shape_fn((p.lines.len(), 2), |(i, j)| p.lines[i][j]);
        d.set_item("lines", lines.into_pyarray(py))?;
        let b = Array2::from_shape_fn((p.b_lines.len(), 6), |(i, j)| p.b_lines[i][j]);
        d.set_item("b_lines", b.into_pyarray(py))?;
        Ok(d)
    }

    /// The method `method` runs for the measured spread of `S_l` between lines.
    fn resolve_method(&self, method: &str, spread: f32) -> PyResult<&'static str> {
        Ok(Method::from_name(method)
            .map_err(err)?
            .resolve(spread)
            .name())
    }

    /// Coil maps `(coil, h, w)` on the object cells (`fine`) or the pixel centres.
    #[pyo3(signature = (n_coils, seed, fine, threads=None))]
    fn coil_maps<'py>(
        &self,
        py: Python<'py>,
        n_coils: usize,
        seed: Option<u64>,
        fine: bool,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, numpy::PyArray3<C32>>> {
        let t = threads_of(threads)?;
        let maps = py
            .detach(|| twin::coil_maps(&self.p, n_coils, seed, fine, t))
            .map_err(err)?;
        let (h, w) = if fine { self.p.g.cells } else { self.p.matrix };
        let a = numpy::ndarray::Array3::from_shape_vec((n_coils, h, w), maps)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(a.into_pyarray(py))
    }

    /// Scans the maps into `out` `(coil, line, nx)`; returns the method that ran.
    #[pyo3(signature = (maps, coils, out, method="auto", noise_seed=None, threads=None, spread=None, tensor=None))]
    #[allow(clippy::too_many_arguments)]
    fn scan_cpu(
        &self,
        py: Python<'_>,
        maps: [PyReadonlyArray2<'_, f32>; 7],
        coils: PyReadonlyArray3<'_, C32>,
        mut out: PyReadwriteArray3<'_, C32>,
        method: &str,
        noise_seed: Option<u64>,
        threads: Option<usize>,
        spread: Option<PyReadonlyArray3<'_, f32>>,
        tensor: Option<PyReadonlyArray3<'_, f32>>,
    ) -> PyResult<&'static str> {
        let t = threads_of(threads)?;
        let method = Method::from_name(method).map_err(err)?;
        for m in &maps {
            if m.shape() != [self.p.g.cells.0, self.p.g.cells.1] {
                return Err(PyValueError::new_err(format!(
                    "every map must be {:?}, got {:?}",
                    self.p.g.cells,
                    m.shape()
                )));
            }
        }
        let names = ["t1_ms", "t2_ms", "pd", "adc", "ppm", "b0_hz", "b1_scale"];
        let mut s: [&[f32]; 7] = [&[]; 7];
        for ((slot, m), name) in s.iter_mut().zip(&maps).zip(names) {
            *slot = c_slice(name, m)?;
        }
        let object = Object {
            t1_ms: s[0],
            t2_ms: s[1],
            pd: s[2],
            adc: s[3],
            ppm: s[4],
            b0_hz: s[5],
            b1: s[6],
            spread: spread
                .as_ref()
                .map(|m| c_slice("b0_spread_hz", m))
                .transpose()?,
            tensor: tensor
                .as_ref()
                .map(|m| c_slice("the diffusion tensor", m))
                .transpose()?,
        };
        let coils = c_slice("coil maps", &coils)?;
        let want = [
            coils.len() / self.p.g.cells(),
            self.p.lines.len(),
            self.p.matrix.1,
        ];
        if out.shape() != want {
            return Err(PyValueError::new_err(format!(
                "out must be {want:?}, got {:?}",
                out.shape()
            )));
        }
        let out = c_slice_mut("out", &mut out)?;
        py.detach(|| {
            let got = twin::simulate(&self.p, &object, coils, method, t)?;
            out.copy_from_slice(&got.kspace);
            if let Some(seed) = noise_seed {
                twin::add_noise(&self.p, out, seed, t)?;
            }
            Ok(got.method.name())
        })
        .map_err(err)
    }
}

/// The plan of `seq` on an object grid of `cells` `(ny os, nx os)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn scanner_plan(
    py: Python<'_>,
    seq: &Bound<'_, PySeq>,
    cells: (usize, usize),
    fov_mm: (f64, f64),
    slice_mm: f64,
    field_t: f64,
    adc_known: bool,
    snr0: f64,
    noise_crossover_t: f64,
) -> PyResult<PyPlan> {
    let seq = seq.get();
    let defined_fov_m = match seq.seq.definitions.get("FOV") {
        None => None,
        Some(v) => {
            let f: Vec<f64> = v
                .split_whitespace()
                .filter_map(|x| x.parse().ok())
                .collect();
            if f.len() < 2 {
                return Err(PyValueError::new_err(format!(
                    "unreadable FOV definition {v:?}"
                )));
            }
            Some((f[0], f[1]))
        }
    };
    let g = Geometry {
        cells,
        fov_mm,
        slice_mm,
        field_t,
        adc_known,
        snr0,
        noise_crossover_t,
        defined_fov_m,
    };
    let p = py.detach(|| twin::plan(&seq.timeline, g)).map_err(err)?;
    Ok(PyPlan { p })
}

/// SNR at `field_t` over that at 3 T.
#[pyfunction]
fn scanner_snr_gain(field_t: f64, noise_crossover_t: f64) -> f64 {
    twin::snr_gain(field_t, noise_crossover_t)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPlan>()?;
    m.add_function(wrap_pyfunction!(scanner_snr_gain, m)?)?;
    m.add_function(wrap_pyfunction!(scanner_plan, m)?)
}
