//! Python bindings of `kernels/sequence`: the host plan of a played sequence (read by both
//! backends) and the CPU engine.

use super::super::core::error::Error;
use super::super::kernels::scanner_twin::{Object, seeded};
use super::super::kernels::sequence::{self as engine, B0Axis, Graph, Grid, Pose, Poses};
use super::super::pulseq::{Gradients, Program, Readout, program, program_with, pulses};
use super::plane::{err, threads_of};
use super::pulseq::PySeq;
use super::{c_slice, c_slice_mut};
use num_complex::Complex;
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray2};
use numpy::{PyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type C32 = Complex<f32>;

#[pyclass(name = "SequencePlan", frozen)]
pub(super) struct PySequencePlan {
    pub program: Program,
    pub graph: Graph,
    pub grid: Grid,
    pub poses: Poses,
    /// The trajectory of the sequence as written, when the played one differs.
    nominal_k: Option<Vec<f64>>,
}

fn trajectory(r: &[Readout]) -> Vec<f64> {
    r.iter()
        .flat_map(|r| r.q.iter().flatten().copied())
        .collect()
}

#[pymethods]
impl PySequencePlan {
    /// The played trajectory and times, one row per sample, and the sizes of the state graph.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let r = &self.program.readouts;
        let n = self.program.samples();
        let rows = |q: Vec<f64>| {
            Array2::from_shape_vec((n, 3), q).map_err(|e| PyValueError::new_err(e.to_string()))
        };
        d.set_item("k", rows(trajectory(r))?.into_pyarray(py))?;
        if let Some(q) = &self.nominal_k {
            d.set_item("k_nominal", rows(q.clone())?.into_pyarray(py))?;
        }
        let t: Vec<f64> = r.iter().flat_map(|r| r.t_s.iter().copied()).collect();
        d.set_item("t_s", PyArray1::from_vec(py, t))?;
        d.set_item("samples", r.iter().map(|r| r.t_s.len()).collect::<Vec<_>>())?;
        d.set_item("dwell_s", r.iter().map(|r| r.dwell_s).collect::<Vec<_>>())?;
        d.set_item("periods", self.program.periods.len())?;
        d.set_item("states", self.graph.states)?;
        d.set_item("dropped", self.graph.dropped)?;
        // The diffusion weighting of the least weighted coherence of each readout.
        let least = |s: &Vec<engine::Seen>| s.iter().map(|s| s.b).fold(f64::INFINITY, f64::min);
        let b: Vec<f64> = self
            .graph
            .seen
            .iter()
            .map(least)
            .filter(|b| b.is_finite())
            .collect();
        d.set_item("b_max", b.into_iter().fold(0.0, f64::max))?;
        Ok(d)
    }

    /// Plays into `out` `(coil, sample)`; `noise_std` holds one level per readout.
    #[pyo3(signature = (maps, t2_prime, coils, out, noise_std, noise_seed=None, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn play_cpu(
        &self,
        py: Python<'_>,
        maps: [PyReadonlyArray2<'_, f32>; 7],
        t2_prime: Option<PyReadonlyArray2<'_, f32>>,
        coils: PyReadonlyArray3<'_, C32>,
        mut out: PyReadwriteArray2<'_, C32>,
        noise_std: Vec<f64>,
        noise_seed: Option<u64>,
        threads: Option<usize>,
    ) -> PyResult<()> {
        let t = threads_of(threads)?;
        let names = ["t1_ms", "t2_ms", "pd", "adc", "ppm", "b0_hz", "b1_scale"];
        let mut s: [&[f32]; 7] = [&[]; 7];
        for ((slot, m), name) in s.iter_mut().zip(&maps).zip(names) {
            *slot = c_slice(name, m)?;
        }
        let [t1_ms, t2_ms, pd, adc, ppm, b0_hz, b1] = s;
        let object = Object {
            t1_ms,
            t2_ms,
            pd,
            adc,
            ppm,
            b0_hz,
            b1,
        };
        let t2_prime = t2_prime
            .as_ref()
            .map(|m| c_slice("t2_prime_ms", m))
            .transpose()?;
        let (h, w) = self.grid.cells;
        if coils.shape()[1..] != [h, w] {
            return Err(PyValueError::new_err(format!(
                "coil maps must be (coil, {h}, {w}), got {:?}",
                coils.shape()
            )));
        }
        let want = [
            coils.shape()[0] / self.poses.count(),
            self.program.samples(),
        ];
        if out.shape() != want {
            return Err(PyValueError::new_err(format!(
                "out must be {want:?}, got {:?}",
                out.shape()
            )));
        }
        let coils = c_slice("coil maps", &coils)?;
        let out = c_slice_mut("out", &mut out)?;
        py.detach(|| {
            let (p, g) = (&self.program, &self.graph);
            let (grid, poses) = (&self.grid, &self.poses);
            out.copy_from_slice(&engine::play_posed(
                p, g, grid, poses, &object, t2_prime, coils, t,
            )?);
            match noise_seed {
                Some(seed) => engine::add_noise(p, out, &noise_std, seed, t),
                None => Ok(()),
            }
        })
        .map_err(err)
    }
}

/// Adds `N(0, std^2)` to both parts of `out` `(coil, sample)`, one level per readout.
#[pyfunction]
#[pyo3(signature = (plan, out, noise_std, noise_seed, threads=None))]
fn sequence_noise(
    py: Python<'_>,
    plan: &Bound<'_, PySequencePlan>,
    mut out: PyReadwriteArray2<'_, C32>,
    noise_std: Vec<f64>,
    noise_seed: u64,
    threads: Option<usize>,
) -> PyResult<()> {
    let t = threads_of(threads)?;
    let p = &plan.get().program;
    if out.shape()[1] != p.samples() {
        return Err(PyValueError::new_err("out must be (coil, sample)"));
    }
    let out = c_slice_mut("out", &mut out)?;
    py.detach(|| engine::add_noise(p, out, &noise_std, noise_seed, t))
        .map_err(err)
}

/// Every RF pulse of `seq` with its samples and the z gradient under it.
#[pyfunction]
fn sequence_pulses<'py>(
    py: Python<'py>,
    seq: &Bound<'py, PySeq>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let seq = &seq.get().seq;
    let shapes = py.detach(|| pulses(seq)).map_err(err)?;
    shapes
        .into_iter()
        .map(|s| {
            let d = PyDict::new(py);
            d.set_item("flip_deg", s.flip_deg)?;
            d.set_item("excitation", s.excitation)?;
            d.set_item("t_s", PyArray1::from_vec(py, s.t_s))?;
            d.set_item("dt_s", PyArray1::from_vec(py, s.dt_s))?;
            d.set_item("re", PyArray1::from_vec(py, s.re))?;
            d.set_item("im", PyArray1::from_vec(py, s.im))?;
            d.set_item("gz", s.gz)?;
            d.set_item("gz_spread", s.gz_spread)?;
            Ok(d)
        })
        .collect()
}

/// The plan of `seq` on an object grid of `cells` `(ny os, nx os)` for an image of `matrix`.
/// `concomitant` is the axis of B0, or None to leave the concomitant fields out.
#[pyfunction]
#[pyo3(signature = (seq, cells, matrix, fov_mm, slice_mm, field_t, offset_mm, concomitant, min_amplitude,
    gradient_delay_s=None, eddy=None, flip_scale=None, poses=None, pose_of_excitation=None,
    merge_per_m=None))]
#[allow(clippy::too_many_arguments)]
fn sequence_plan(
    py: Python<'_>,
    seq: &Bound<'_, PySeq>,
    cells: (usize, usize),
    matrix: (usize, usize),
    fov_mm: (f64, f64),
    slice_mm: f64,
    field_t: f64,
    offset_mm: f64,
    concomitant: Option<&str>,
    min_amplitude: f64,
    gradient_delay_s: Option<[f64; 3]>,
    eddy: Option<Vec<(f64, f64)>>,
    flip_scale: Option<Vec<f64>>,
    poses: Option<Vec<[f64; 12]>>,
    pose_of_excitation: Option<Vec<usize>>,
    merge_per_m: Option<f64>,
) -> PyResult<PySequencePlan> {
    let concomitant = concomitant
        .map(B0Axis::from_name)
        .transpose()
        .map_err(err)?;
    let grid = Grid {
        cells,
        matrix,
        fov_mm,
        slice_mm,
        field_t,
        offset_mm,
        concomitant,
    };
    let seq = &seq.get().seq;
    let errors = Gradients {
        delay_s: gradient_delay_s.unwrap_or([0.0; 3]),
        eddy: eddy.unwrap_or_default(),
    };
    let poses = Poses {
        poses: poses
            .unwrap_or_default()
            .iter()
            .map(|v| Pose {
                rot: std::array::from_fn(|a| std::array::from_fn(|b| v[3 * a + b])),
                d: [v[9], v[10], v[11]],
            })
            .collect(),
        of_excitation: pose_of_excitation.unwrap_or_default(),
    };
    let scale = flip_scale;
    py.detach(|| {
        grid.check()?;
        let mut played = program_with(seq, field_t, &errors)?;
        let nominal_k = if errors.is_zero() {
            None
        } else {
            Some(trajectory(&program(seq, field_t)?.readouts))
        };
        if let Some(scale) = &scale {
            if scale.len() != played.periods.len() || scale.iter().any(|v| !v.is_finite()) {
                return Err(Error::Value(format!(
                    "play: one finite flip scale is needed per RF pulse, {}",
                    played.periods.len()
                )));
            }
            for (p, s) in played.periods.iter_mut().zip(scale) {
                p.flip_deg *= s;
            }
        }
        poses.check(&played)?;
        // Without concomitant fields a readout needs no cut where its gradient changes, and one
        // cut per 8 samples of an eddy-distorted readout is what would cost.
        if !errors.is_zero() && grid.concomitant.is_none() {
            for r in &mut played.readouts {
                let n = r.t_s.len();
                r.segments.truncate(1);
                if let Some(s) = r.segments.first_mut() {
                    s.end = n;
                }
            }
        }
        let unit = merge_per_m.unwrap_or(engine::SAME_K);
        let graph = engine::graph_merging(&played, &grid, min_amplitude, unit)?;
        Ok(PySequencePlan {
            program: played,
            graph,
            grid,
            poses,
            nominal_k,
        })
    })
    .map_err(err)
}

/// The scanner twin's seeded coil maps `(coil, h, w)` on the cells (`fine`) or pixel centres.
#[pyfunction]
#[pyo3(signature = (matrix, cells, n_coils, seed, fine, threads=None))]
fn scanner_coil_maps<'py>(
    py: Python<'py>,
    matrix: (usize, usize),
    cells: (usize, usize),
    n_coils: usize,
    seed: Option<u64>,
    fine: bool,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<C32>>> {
    let t = threads_of(threads)?;
    let maps = py
        .detach(|| seeded(matrix, cells, n_coils, seed, fine, t))
        .map_err(err)?;
    let (h, w) = if fine { cells } else { matrix };
    Array3::from_shape_vec((n_coils, h, w), maps)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySequencePlan>()?;
    m.add_function(wrap_pyfunction!(sequence_plan, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_noise, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_pulses, m)?)?;
    m.add_function(wrap_pyfunction!(scanner_coil_maps, m)?)
}
