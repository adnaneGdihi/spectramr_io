//! Python bindings of `kernels/sequence`: the host plan of a played sequence (read by both
//! backends) and the CPU engine.

use super::super::core::error::Error;
use super::super::kernels::scanner_twin::{Object, seeded};
use super::super::kernels::sequence::{self as engine, B0Axis, Graph, Grid, Pose, Poses};
use super::super::pulseq::{
    Gradients, Program, PulseEvent, Readout, adc_frequencies, moments, program, program_full,
    program_with, pulse_events, pulses, roles,
};
use super::plane::{err, threads_of};
use super::pulseq::PySeq;
use super::{c_slice, c_slice_mut};
use num_complex::Complex;
use numpy::PyReadwriteArray2;
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use numpy::{PyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type C32 = Complex<f32>;
type Dicts<'py> = Vec<Bound<'py, PyDict>>;

#[pyclass(name = "SequencePlan", frozen)]
pub(super) struct PySequencePlan {
    pub program: Program,
    pub graph: Graph,
    pub grid: Grid,
    pub poses: Poses,
    pub layers: Vec<engine::Layer>,
    /// The kind of every RF pulse in the rotations a play is given; empty for hard pulses.
    pub spin_of: Vec<usize>,
    /// The trajectory of the sequence as written, when the played one differs.
    nominal_k: Option<Vec<f64>>,
    /// The routes as the device reads them, cut once for all plays.
    #[cfg(feature = "cuda")]
    pub steps: std::sync::OnceLock<crate::backend::cuda::sequence::Steps>,
}

impl PySequencePlan {
    #[cfg(feature = "cuda")]
    pub(super) fn spin_kinds(&self) -> usize {
        self.spin_of.iter().map(|k| k + 1).max().unwrap_or(0)
    }

    pub(super) fn spins_given(&self, given: bool) -> PyResult<()> {
        if given == self.spin_of.is_empty() {
            return Err(PyValueError::new_err(
                "play: the rotations of the pulses go with a plan made for them",
            ));
        }
        Ok(())
    }

    pub(super) fn one_per_readout(&self, taken: Option<&[bool]>) -> PyResult<()> {
        match taken {
            Some(t) if t.len() != self.program.readouts.len() => {
                Err(PyValueError::new_err(format!(
                    "play: readouts must hold one bool per readout, {}",
                    self.program.readouts.len()
                )))
            }
            _ => Ok(()),
        }
    }
}

/// `[R row by row, d]` of every pose, and the one of each excitation.
pub(super) fn poses_of(rows: Option<Vec<[f64; 12]>>, of_excitation: Option<Vec<usize>>) -> Poses {
    Poses {
        poses: rows
            .unwrap_or_default()
            .iter()
            .map(|v| Pose {
                rot: std::array::from_fn(|a| std::array::from_fn(|b| v[3 * a + b])),
                d: [v[9], v[10], v[11]],
            })
            .collect(),
        of_excitation: of_excitation.unwrap_or_default(),
    }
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
        let excitation = |r: &Readout| self.program.periods[r.period].excitation;
        d.set_item("excitation", r.iter().map(excitation).collect::<Vec<_>>())?;
        d.set_item("states", self.graph.states)?;
        d.set_item("held", self.graph.held)?;
        d.set_item("combinable", engine::combinable(&self.program, &self.grid))?;
        d.set_item("dropped", self.graph.dropped)?;
        if self.poses.turns() != engine::Turns::None {
            d.set_item("merged", self.graph.merged)?;
        }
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
    #[pyo3(signature = (maps, t2_prime, coils, out, noise_std, noise_seed=None, threads=None, warp=None, readouts=None, spread=None, spins=None))]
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
        warp: Option<PyReadonlyArray2<'_, f32>>,
        readouts: Option<Vec<bool>>,
        spread: Option<PyReadonlyArray3<'_, f32>>,
        spins: Option<PyReadonlyArray3<'_, C32>>,
    ) -> PyResult<()> {
        self.spins_given(spins.is_some())?;
        let spins = spins.as_ref().map(|m| c_slice("spins", m)).transpose()?;
        self.one_per_readout(readouts.as_deref())?;
        // A readout that sees no coherence adds nothing.
        let some = readouts.map(|taken| {
            let mut g = self.graph.clone();
            for (seen, _) in g.seen.iter_mut().zip(taken).filter(|(_, t)| !t) {
                seen.clear();
            }
            g
        });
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
            spread: spread
                .as_ref()
                .map(|m| c_slice("b0_spread_hz", m))
                .transpose()?,
            tensor: None,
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
        let warp = warp
            .as_ref()
            .map(|m| c_slice("gradient nonlinearity", m))
            .transpose()?;
        let out = c_slice_mut("out", &mut out)?;
        py.detach(|| {
            let (p, g) = (&self.program, some.as_ref().unwrap_or(&self.graph));
            let (grid, poses) = (&self.grid, &self.poses);
            let got = match self.layers.as_slice() {
                [] => {
                    let spins = spins.map(|table| engine::Spins {
                        of_period: &self.spin_of,
                        table,
                    });
                    let spins = spins.as_ref();
                    engine::play_spins(p, g, grid, poses, &object, t2_prime, warp, coils, spins, t)?
                }
                l => engine::play_layers(p, g, grid, poses, &object, t2_prime, warp, coils, l, t)?,
            };
            out.copy_from_slice(&got);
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

/// Adds the engine's noise draws to `out` `(coil, sample)`, one level per sample.
#[pyfunction]
#[pyo3(signature = (out, std, noise_seed, threads=None))]
fn sequence_sample_noise(
    py: Python<'_>,
    mut out: PyReadwriteArray2<'_, C32>,
    std: PyReadonlyArray1<'_, f32>,
    noise_seed: u64,
    threads: Option<usize>,
) -> PyResult<()> {
    let t = threads_of(threads)?;
    let std = c_slice("noise levels", &std)?;
    if out.shape()[1] != std.len() {
        return Err(PyValueError::new_err("out must be (coil, sample)"));
    }
    let out = c_slice_mut("out", &mut out)?;
    py.detach(|| engine::add_sample_noise(out, std, noise_seed, t))
        .map_err(err)
}

/// The played `seq` without a state graph: `(periods, readouts)`, one period per RF pulse with its
/// flip angle, phase and length, and per readout its period, receiver phase, dwell, the sample
/// times from that pulse's centre and the gradient moment from it (cycles/m). `m1` is `int q dt`
/// (cycles s / m) over the period, and for a readout up to its middle sample. `spoiled` periods leave
/// nothing transverse. The gradients come `gradient_delay_s` late and with the `eddy` currents
/// `(amplitude, tau in seconds)`. `full` reads a file whose pulses or readouts have frequency offsets, as
/// a play of full pulses does: its flip angles are then 1 and the gradients those of the file.
#[pyfunction]
#[pyo3(signature = (seq, field_t, gradient_delay_s=[0.0; 3], eddy=vec![], full=false))]
fn sequence_periods<'py>(
    py: Python<'py>,
    seq: &Bound<'py, PySeq>,
    field_t: f64,
    gradient_delay_s: [f64; 3],
    eddy: Vec<(f64, f64)>,
    full: bool,
) -> PyResult<(Dicts<'py>, Dicts<'py>)> {
    let seq = &seq.get().seq;
    let errors = Gradients {
        delay_s: gradient_delay_s,
        eddy,
    };
    if full && !errors.is_zero() {
        return Err(PyValueError::new_err(
            "full pulses take no gradient delay or eddy currents",
        ));
    }
    // Eddy currents would cut the waveform into very many pieces.
    let p = py
        .detach(|| match (full, errors.eddy.is_empty()) {
            (true, _) => program_full(seq, field_t),
            (false, true) => program_with(seq, field_t, &errors),
            (false, false) => moments(seq, field_t, &errors),
        })
        .map_err(err)?;
    let periods = p
        .periods
        .iter()
        .map(|v| {
            let d = PyDict::new(py);
            d.set_item("flip_deg", v.flip_deg)?;
            d.set_item("phase_rad", v.phase_rad)?;
            d.set_item("dt_s", v.dt_s)?;
            d.set_item("spoiled", v.spoiled)?;
            d.set_item("q", v.q)?;
            d.set_item("m1", v.m1)?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let readouts = p
        .readouts
        .iter()
        .map(|r| {
            let d = PyDict::new(py);
            d.set_item("period", r.period)?;
            d.set_item("phase_rad", r.phase_rad)?;
            d.set_item("dwell_s", r.dwell_s)?;
            d.set_item("t_s", PyArray1::from_vec(py, r.t_s.clone()))?;
            let q = Array2::from_shape_fn((r.q.len(), 3), |(i, j)| r.q[i][j]);
            d.set_item("q", q.into_pyarray(py))?;
            d.set_item("m1", r.m1)?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((periods, readouts))
}

/// `(excitation, refocusing)` of every RF pulse of `seq` in play order.
#[pyfunction]
fn sequence_pulse_roles(py: Python<'_>, seq: &Bound<'_, PySeq>) -> PyResult<Vec<(bool, bool)>> {
    let seq = &seq.get().seq;
    py.detach(|| roles(seq)).map_err(err)
}

/// Every RF pulse of `seq` in play order: `center_s` from the start, the `use` letter of the file (`u`
/// when it states none, as 1.4 files do), the id of its RF `event`, its `block`, and `wave`, the number
/// of its samples in `sequence_pulses(distinct=True)`.
#[pyfunction]
fn sequence_pulse_events<'py>(
    py: Python<'py>,
    seq: &Bound<'py, PySeq>,
) -> PyResult<Bound<'py, PyDict>> {
    let seq = &seq.get().seq;
    let all = py.detach(|| pulse_events(seq)).map_err(err)?;
    let column = |of: fn(&PulseEvent) -> i64| PyArray1::from_iter(py, all.iter().map(of));
    let d = PyDict::new(py);
    d.set_item(
        "center_s",
        PyArray1::from_iter(py, all.iter().map(|p| p.center_s)),
    )?;
    d.set_item("use", all.iter().map(|p| p.letter).collect::<Vec<char>>())?;
    d.set_item("event", column(|p| p.event as i64))?;
    d.set_item("block", column(|p| p.block as i64))?;
    d.set_item("wave", column(|p| p.wave as i64))?;
    Ok(d)
}

/// The frequency offset in Hz of every ADC event of `seq` in play order.
#[pyfunction]
fn sequence_adc_offsets(seq: &Bound<'_, PySeq>, field_t: f64) -> Vec<f64> {
    adc_frequencies(&seq.get().seq, field_t)
}

/// Every RF pulse of `seq` with its samples and the gradients under it; `field_t` scales the ppm
/// part of its offsets, whose `offset_hz` and `phase_rad` have the sign of the file. `distinct` gives
/// the first pulse of each set of samples alone (`wave` of `sequence_pulse_events`).
#[pyfunction]
#[pyo3(signature = (seq, field_t=0.0, distinct=false))]
fn sequence_pulses<'py>(
    py: Python<'py>,
    seq: &Bound<'py, PySeq>,
    field_t: f64,
    distinct: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let seq = &seq.get().seq;
    let shapes = py.detach(|| pulses(seq, field_t, distinct)).map_err(err)?;
    shapes
        .into_iter()
        .map(|s| {
            let d = PyDict::new(py);
            d.set_item("flip_deg", s.flip_deg)?;
            d.set_item("excitation", s.excitation)?;
            d.set_item("refocusing", s.refocusing)?;
            d.set_item("t_s", PyArray1::from_vec(py, s.t_s))?;
            d.set_item("dt_s", PyArray1::from_vec(py, s.dt_s))?;
            d.set_item("re", PyArray1::from_vec(py, s.re))?;
            d.set_item("im", PyArray1::from_vec(py, s.im))?;
            d.set_item("gz", s.gz)?;
            d.set_item("gz_spread", s.gz_spread)?;
            d.set_item("offset_hz", s.offset_hz)?;
            d.set_item("phase_rad", s.phase_rad)?;
            let grad = Array2::from_shape_fn((s.grad.len(), 3), |(i, j)| s.grad[i][j]);
            d.set_item("grad", grad.into_pyarray(py))?;
            Ok(d)
        })
        .collect()
}

/// The plan of `seq` on an object grid of `cells` `(ny os, nx os)` for an image of `matrix`.
/// `concomitant` is the axis of B0, or None to leave the concomitant fields out. `turns` (`in_plane`
/// or `any`) says how the poses `sequence_tissues` will be given turn: the plan stays that of an
/// object at rest, and keeps every state they may need. `spin_of` makes it a plan for the pulses' own
/// rotations and names the kind of each; `spin_flips` are then rows of one flip angle per pulse whose
/// states are kept.
#[pyfunction]
#[pyo3(signature = (seq, cells, matrix, fov_mm, slice_mm, field_t, offset_mm, concomitant, min_amplitude,
    gradient_delay_s=None, eddy=None, flip_scale=None, poses=None, pose_of_excitation=None,
    merge_per_m=None, layers=None, turns=None, spin_of=None, spin_flips=None))]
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
    layers: Option<Vec<(Vec<f64>, f64)>>,
    turns: Option<&str>,
    spin_of: Option<Vec<usize>>,
    spin_flips: Option<Vec<Vec<f64>>>,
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
        mirror_mm: 0.0,
    };
    let seq = &seq.get().seq;
    let errors = Gradients {
        delay_s: gradient_delay_s.unwrap_or([0.0; 3]),
        eddy: eddy.unwrap_or_default(),
    };
    let poses = poses_of(poses, pose_of_excitation);
    let turns = turns
        .map(engine::Turns::from_name)
        .transpose()
        .map_err(err)?;
    let scale = flip_scale;
    let layers: Vec<engine::Layer> = layers
        .unwrap_or_default()
        .into_iter()
        .map(|(flips, mirror_mm)| engine::Layer { flips, mirror_mm })
        .collect();
    py.detach(|| {
        grid.check()?;
        let spin_of = spin_of.unwrap_or_default();
        let full = !spin_of.is_empty();
        if full && !(errors.is_zero() && layers.is_empty() && scale.is_none()) {
            return Err(Error::Value(
                "play: full pulses take no gradient delay, eddy currents or flip factors".into(),
            ));
        }
        let mut played = match full {
            true => program_full(seq, field_t)?,
            false => program_with(seq, field_t, &errors)?,
        };
        let spin_flips = spin_flips.unwrap_or_default();
        let count = played.periods.len();
        if full && (spin_of.len() != count || spin_flips.is_empty())
            || spin_flips.iter().any(|f| f.len() != count || f.iter().any(|v| !v.is_finite()))
        {
            return Err(Error::Value(format!(
                "play: full pulses need a kind and finite flip angles for each of {count}"
            )));
        }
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
        let wrong = |l: &engine::Layer| {
            l.flips.len() != played.periods.len()
                || l.flips.iter().any(|v| !v.is_finite())
                || !(l.mirror_mm >= 0.0 && l.mirror_mm.is_finite())
                || (l.mirror_mm > 0.0 && grid.concomitant.is_some())
        };
        if layers.iter().any(wrong) || (!layers.is_empty() && scale.is_some()) {
            return Err(Error::Value(
                "play: a layer needs one finite flip factor per RF pulse and a distance of 0 or more"
                    .into(),
            ));
        }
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
        let flips: Vec<Vec<f64>> = match full {
            true => spin_flips,
            false => layers.iter().map(|l| l.flips.clone()).collect(),
        };
        let own = poses.turns();
        let any = turns.unwrap_or(own);
        let mut graph = engine::graph_layers(&played, &grid, min_amplitude, unit, &flips, any)?;
        if own != engine::Turns::None {
            graph = engine::turned(&played, &graph, &grid, &poses, min_amplitude, &flips)?;
        }
        Ok(PySequencePlan {
            program: played,
            graph,
            grid,
            poses,
            layers,
            spin_of,
            nominal_k,
            #[cfg(feature = "cuda")]
            steps: std::sync::OnceLock::new(),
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
    m.add_function(wrap_pyfunction!(sequence_sample_noise, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_periods, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_pulses, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_pulse_events, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_adc_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_pulse_roles, m)?)?;
    m.add_function(wrap_pyfunction!(scanner_coil_maps, m)?)
}
