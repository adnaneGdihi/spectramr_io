//! The coherences every readout of a played sequence sees of a few tissues (`kernels/sequence/tissue`).

use super::super::kernels::sequence::{Reach, Tissues, tabulate};
use super::super::pulseq::{Gradients, moments};
use super::plane::err;
use super::pulseq::PySeq;
use super::sequence::{PySequencePlan, poses_of};
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::borrow::Cow;

/// `plan` is that of `seq` without errors or motion, whose states and slice profile are taken.
/// `tissues` is float64 `(5, T)`: T1 and T2 (s), ADC (mm^2/s), the B1 scale and the summed proton
/// density. Returns `q` `(readout, sample, 3)`, the moment as played since the RF pulse (cycles/m); per
/// coherence its `readout`, `k` `(n, 4)` (cycles/m in the object's frame at that pulse, and turns),
/// `tau_s`, its share `past_s` `(n, pose)` in every pose (no column for one pose) and `amplitude` `(n, T)`; and `merged`, the
/// largest amplitude taken to lie where it does not times the radians it is off. `reach` is the largest
/// `|x|, |y|, |z|` of a cell (m) and how much its off-resonance differs between the poses (Hz).
#[pyfunction]
#[pyo3(signature = (plan, seq, tissues, gradient_delay_s, eddy, reach, poses=None, pose_of_excitation=None))]
#[allow(clippy::too_many_arguments)]
fn sequence_tissues<'py>(
    py: Python<'py>,
    plan: &Bound<'py, PySequencePlan>,
    seq: &Bound<'py, PySeq>,
    tissues: PyReadonlyArray2<'py, f64>,
    gradient_delay_s: [f64; 3],
    eddy: Vec<(f64, f64)>,
    reach: [f64; 4],
    poses: Option<Vec<[f64; 12]>>,
    pose_of_excitation: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    if tissues.shape()[0] != 5 {
        return Err(PyValueError::new_err("tissues must be (5, T)"));
    }
    let table = tissues.as_array().to_owned();
    let row = |i: usize| table.row(i).to_vec();
    let [t1, t2, adc, b1, mass] = std::array::from_fn(row);
    let (plan, seq) = (plan.get(), &seq.get().seq);
    let poses = poses_of(poses, pose_of_excitation);
    let errors = Gradients {
        delay_s: gradient_delay_s,
        eddy,
    };
    let written = errors.is_zero();
    let (program, got) = py
        .detach(|| {
            let p = match written {
                true => Cow::Borrowed(&plan.program),
                false => Cow::Owned(moments(seq, plan.grid.field_t, &errors)?),
            };
            let tissues = Tissues {
                t1_s: &t1,
                t2_s: &t2,
                adc: &adc,
                b1: &b1,
                mass: &mass,
            };
            let [x, y, z, hz] = reach;
            let reach = Reach { m: [x, y, z], hz };
            let (g, layers) = (&plan.graph, &plan.layers);
            tabulate(&p, g, &plan.grid, &poses, layers, &tissues, &reach, written).map(|t| (p, t))
        })
        .map_err(err)?;
    let reads = &program.readouts;
    let ns = reads.first().map_or(0, |r| r.q.len());
    if reads.iter().any(|r| r.q.len() != ns) {
        return Err(PyValueError::new_err(
            "the readouts differ in length, which play by tissue does not serve",
        ));
    }
    let d = PyDict::new(py);
    let q = Array3::from_shape_fn((reads.len(), ns, 3), |(i, j, a)| reads[i].q[j][a]);
    d.set_item("q", q.into_pyarray(py))?;
    let n = got.seen.len();
    let readout = got.seen.iter().map(|s| s.readout as i64).collect();
    d.set_item("readout", PyArray1::from_vec(py, readout))?;
    let k = Array2::from_shape_fn((n, 4), |(i, a)| got.seen[i].k[a]);
    d.set_item("k", k.into_pyarray(py))?;
    let tau = got.seen.iter().map(|s| s.tau).collect();
    d.set_item("tau_s", PyArray1::from_vec(py, tau))?;
    let share = got.past.len() / n.max(1);
    let past = Array2::from_shape_vec((n, share), got.past)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    d.set_item("past_s", past.into_pyarray(py))?;
    let amp = Array2::from_shape_vec((n, t1.len()), got.amp)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    d.set_item("amplitude", amp.into_pyarray(py))?;
    d.set_item("merged", got.merged)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sequence_tissues, m)?)
}
