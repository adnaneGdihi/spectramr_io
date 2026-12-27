//! The readouts of a sequence as its scanner plays them, without a state graph: what the closed form
//! needs of gradient errors and concomitant fields.

use super::super::pulseq::{Gradients, lags, program_with};
use super::plane::err;
use super::pulseq::PySeq;
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Gradients that differ by at most this share of the largest one are taken as their mean.
const ALIKE: f64 = 0.01;

/// `(t_s, lag)` of `sequence_lags`.
type Lags<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray3<f64>>);

/// `nodes` with neighbours of nearly one gradient joined, none across a cut, and where the cuts now
/// lie. The moment is kept; a quantity quadratic in the gradient is off by its variance in a join,
/// at most `ALIKE^2` of the largest. Eddy currents otherwise leave hundreds of nodes a period.
fn joined(nodes: &[[f64; 4]], cuts: &[usize], alike: f64) -> (Vec<[f64; 4]>, Vec<usize>) {
    let (mut out, mut at): (Vec<[f64; 4]>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut first = [0.0; 4];
    for (i, n) in nodes.iter().enumerate() {
        while at.len() < cuts.len() && cuts[at.len()] <= i {
            at.push(out.len());
        }
        let open = i > 0 && !cuts.contains(&i);
        match out.last_mut() {
            Some(o) if open && (1..4).all(|a| (n[a] - first[a]).abs() <= alike) => {
                let total = o[0] + n[0];
                (1..4).for_each(|a| o[a] += (n[a] - o[a]) * n[0] / total);
                o[0] = total;
            }
            _ => {
                first = *n;
                out.push(*n);
            }
        }
    }
    at.resize(cuts.len(), out.len());
    (out, at)
}

/// Per readout of the played `seq`: `q` `(readout, sample, 3)`, the gradient moment since its RF
/// pulse (cycles/m), and `period`, that pulse. With `nodes`, also what integrates a quantity that is
/// not linear in the gradient: `nodes` `(readout, n, 4)` of `[seconds, gx, gy, gz]` (Hz/m), padded
/// with zero seconds; and, per run of samples of one gradient, `before` (nodes ahead of its centre),
/// `mid_s`, `grad` `(readout, run, 3)` and `run_of_sample`, which all readouts must share.
#[pyfunction]
#[pyo3(signature = (seq, field_t, gradient_delay_s, eddy, nodes=false))]
fn sequence_lines<'py>(
    py: Python<'py>,
    seq: &Bound<'py, PySeq>,
    field_t: f64,
    gradient_delay_s: [f64; 3],
    eddy: Vec<(f64, f64)>,
    nodes: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let seq = &seq.get().seq;
    let errors = Gradients {
        delay_s: gradient_delay_s,
        eddy,
    };
    let p = py
        .detach(|| program_with(seq, field_t, &errors))
        .map_err(err)?;
    let reads = &p.readouts;
    let ns = reads.first().map_or(0, |r| r.q.len());
    let runs = |r: &super::super::pulseq::Readout| -> Vec<(usize, usize)> {
        r.segments.iter().map(|s| (s.first, s.end)).collect()
    };
    let shared = reads.first().map(runs).unwrap_or_default();
    if reads.iter().any(|r| r.q.len() != ns) || (nodes && reads.iter().any(|r| runs(r) != shared)) {
        return Err(PyValueError::new_err(
            "closed form: the readouts differ in length or in where their gradient changes",
        ));
    }
    let d = PyDict::new(py);
    let q = Array3::from_shape_fn((reads.len(), ns, 3), |(i, j, a)| reads[i].q[j][a]);
    d.set_item("q", q.into_pyarray(py))?;
    let period = reads.iter().map(|r| r.period as i64).collect();
    d.set_item("period", PyArray1::<i64>::from_vec(py, period))?;
    if !nodes {
        return Ok(d);
    }
    let rows: Vec<_> = py.detach(|| {
        let all = p.periods.iter().flat_map(|p| &p.nodes);
        let most = all
            .flat_map(|n| &n[1..])
            .fold(0.0f64, |m, v| m.max(v.abs()));
        let row = |r: &super::super::pulseq::Readout| {
            let cuts: Vec<usize> = r.segments.iter().map(|s| s.nodes).collect();
            let end = cuts.last().copied().unwrap_or(0);
            joined(&p.periods[r.period].nodes[..end], &cuts, ALIKE * most)
        };
        reads.iter().map(row).collect()
    });
    let most = rows.iter().map(|r| r.0.len()).max().unwrap_or(0);
    let table = Array3::from_shape_fn((reads.len(), most, 4), |(i, j, a)| {
        rows[i].0.get(j).map_or(0.0, |n| n[a])
    });
    d.set_item("nodes", table.into_pyarray(py))?;
    let size = (reads.len(), shared.len());
    let before = Array2::from_shape_fn(size, |(i, s)| rows[i].1[s] as i64);
    d.set_item("before", before.into_pyarray(py))?;
    let mid = Array2::from_shape_fn(size, |(i, s)| reads[i].segments[s].mid_s);
    d.set_item("mid_s", mid.into_pyarray(py))?;
    let grad = Array3::from_shape_fn((size.0, size.1, 3), |(i, s, a)| {
        reads[i].segments[s].grad[a]
    });
    d.set_item("grad", grad.into_pyarray(py))?;
    let run = (0..ns)
        .map(|j| {
            shared
                .iter()
                .position(|&(a, b)| a <= j && j < b)
                .unwrap_or(0) as i64
        })
        .collect();
    d.set_item("run_of_sample", PyArray1::<i64>::from_vec(py, run))?;
    Ok(d)
}

/// `(t_s, lag)` of `seq` at every pulse centre and one repetition after the last: `t_s` `(pulse + 1,)` since the
/// first and `lag` `(pulse + 1, term, 3)` in Hz/m, what an eddy current of each time constant `tau_s` holds there per
/// unit of its amplitude.
#[pyfunction]
fn sequence_lags<'py>(
    py: Python<'py>,
    seq: &Bound<'py, PySeq>,
    gradient_delay_s: [f64; 3],
    tau_s: Vec<f64>,
) -> PyResult<Lags<'py>> {
    let seq = &seq.get().seq;
    let (t, lag) = py
        .detach(|| lags(seq, gradient_delay_s, &tau_s))
        .map_err(err)?;
    let lag = Array3::from_shape_fn((t.len(), tau_s.len(), 3), |(i, j, a)| lag[i][j][a]);
    Ok((PyArray1::from_vec(py, t), lag.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sequence_lags, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_lines, m)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_keep_the_moment_and_stop_at_cuts() {
        let nodes = [
            [1.0, 10.0, 0.0, 0.0],
            [3.0, 10.2, 0.0, 0.0],
            [1.0, 10.1, 0.0, 0.0],
            [1.0, 0.0, 5.0, 0.0],
        ];
        let (out, at) = joined(&nodes, &[2, 4, 4], 0.5);
        assert_eq!((out.len(), at), (3, vec![1, 3, 3]));
        let moment = |n: &[[f64; 4]], a: usize| n.iter().map(|n| n[0] * n[a]).sum::<f64>();
        for a in 1..4 {
            assert!((moment(&nodes, a) - moment(&out, a)).abs() < 1e-12);
        }
        assert_eq!(joined(&[], &[0, 0], 1.0), (vec![], vec![0, 0]));
    }
}
