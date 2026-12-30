//! CUDA bindings of the sequence engine (`--features cuda`): every argument is a torch tensor
//! checked for device, contiguity, dtype and size. `spectramr_io.sequence_entries` owns them.

use super::cuda_arg::{at_least, buf};
use super::plane::err;
use super::scanner_twin_cuda::ptr;
use super::sequence::PySequencePlan;
use crate::backend::cuda::sequence::{self as cuda, Buffers, Room};
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn steps(p: &PySequencePlan) -> &cuda::Steps {
    p.steps.get_or_init(|| cuda::Steps::of(&p.graph))
}

/// The host tables the kernels read, by name; upload them unchanged.
#[pyfunction]
fn gpu_sequence_tables<'py>(
    py: Python<'py>,
    plan: &Bound<'py, PySequencePlan>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = plan.get();
    let t = py.detach(|| cuda::tables(&p.program, &p.graph, steps(p), &p.grid, &p.poses));
    let d = PyDict::new(py);
    d.set_item("nodes", PyArray1::from_vec(py, t.nodes))?;
    d.set_item("routes", PyArray1::from_vec(py, t.routes))?;
    d.set_item("route_b", PyArray1::from_vec(py, t.route_b))?;
    d.set_item("route_bt", PyArray1::from_vec(py, t.route_bt))?;
    d.set_item("chunks", PyArray1::from_vec(py, t.chunks))?;
    d.set_item("samples", PyArray1::from_vec(py, t.samples))?;
    d.set_item("place", PyArray1::from_vec(py, t.place))?;
    d.set_item("keys", PyArray1::from_vec(py, t.keys))?;
    d.set_item("poses", PyArray1::from_vec(py, t.poses))?;
    Ok(d)
}

/// The bytes the scratch `work` of [`gpu_sequence_play`] must hold for `occupied` cells.
#[pyfunction]
#[pyo3(signature = (plan, n_coils, occupied, direct=false))]
fn gpu_sequence_work(
    plan: &Bound<'_, PySequencePlan>,
    n_coils: usize,
    occupied: usize,
    direct: bool,
) -> usize {
    room_and_work(plan.get(), n_coils, occupied, direct).1
}

/// The plan of a play and the bytes it takes: the one play is checked against and runs by.
fn room_and_work(
    p: &PySequencePlan,
    n_coils: usize,
    occupied: usize,
    direct: bool,
) -> (Option<Room>, usize) {
    let (prog, n_coils) = (&p.program, n_coils.max(1));
    let room = cuda::plan(prog, &p.graph, &p.grid, &p.poses, n_coils, occupied, direct);
    (room, cuda::work_bytes(prog, &p.grid, n_coils, room))
}

/// Plays into `out` `(coil, sample)`, zeroed; `tables` are the uploads of
/// [`gpu_sequence_tables`], `at` the cells with a proton density above 0, `amp` and `next` hold
/// `(states, 3, cells of at)`. `same` is `(rep, of)`, int32: the cells of `rep` alone are followed, and
/// cell i of `at` evolves as cell `of[i]` of them; its T1, T2, ADC and B1 must be equal. `direct` sums
/// the cells for every sample: the definition the matrix products are tested against.
#[pyfunction]
#[pyo3(signature = (plan, device, stream, maps, t2_prime, coils, tables, at, amp, next, cycles, coef, work, status, out, same=None, capacity=1, warp=None, readouts=None, spread=None, direct=false, spins=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_sequence_play(
    py: Python<'_>,
    plan: &Bound<'_, PySequencePlan>,
    device: i32,
    stream: u64,
    maps: Vec<Bound<'_, PyAny>>,
    t2_prime: Option<Bound<'_, PyAny>>,
    coils: &Bound<'_, PyAny>,
    tables: &Bound<'_, PyDict>,
    at: &Bound<'_, PyAny>,
    amp: &Bound<'_, PyAny>,
    next: &Bound<'_, PyAny>,
    cycles: &Bound<'_, PyAny>,
    coef: &Bound<'_, PyAny>,
    work: &Bound<'_, PyAny>,
    status: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    same: Option<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
    capacity: usize,
    warp: Option<Bound<'_, PyAny>>,
    readouts: Option<Vec<bool>>,
    spread: Option<Bound<'_, PyAny>>,
    direct: bool,
    spins: Option<Bound<'_, PyAny>>,
) -> PyResult<()> {
    let p = plan.get();
    p.one_per_readout(readouts.as_deref())?;
    let n = p.grid.cells.0 * p.grid.cells.1;
    let blocks: usize = coils.getattr("shape")?.get_item(0)?.extract()?;
    let count = p.poses.count();
    if !blocks.is_multiple_of(count) {
        return Err(PyValueError::new_err(
            "coil maps must hold one set per pose",
        ));
    }
    let n_coils = blocks / count;
    let map = |t: &Bound<'_, PyAny>| ptr(t, "map", device, "float32", n);
    // b0 and b1 (the last two) hold a block per pose.
    let maps = maps
        .iter()
        .enumerate()
        .map(|(i, t)| {
            ptr(
                t,
                "map",
                device,
                "float32",
                if i < 5 { n } else { count * n },
            )
        })
        .collect::<PyResult<Vec<u64>>>()?;
    let maps =
        <[u64; 7]>::try_from(maps).map_err(|_| PyValueError::new_err("seven maps are needed"))?;
    let table = |name: &str, dtype: &str, len: usize| -> PyResult<u64> {
        let t = tables
            .get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("table {name} is missing")))?;
        if len == 0 {
            Ok(0)
        } else {
            ptr(&t, name, device, dtype, len)
        }
    };
    // `n` counts all cells, `occupied` those the amplitudes are kept for.
    let occupied: usize = at.getattr("shape")?.get_item(0)?.extract()?;
    let steps = steps(p);
    let routes = steps.rows.len();
    let nodes: usize = p.program.periods.iter().map(|p| p.nodes.len()).sum();
    let seen = p.program.readouts.iter().zip(&p.graph.seen);
    let samples: usize = seen.map(|(r, s)| r.t_s.len() * s.len()).sum();
    let evolved: usize = match &same {
        Some((rep, _)) => rep.getattr("shape")?.get_item(0)?.extract()?,
        None => occupied,
    };
    // These act on a cell by its place, not by its tissue.
    let placed = warp.is_some() || !p.poses.poses.is_empty() || p.grid.concomitant.is_some();
    p.spins_given(spins.is_some())?;
    if same.is_some() && (placed || spins.is_some() || occupied == 0 || evolved == 0) {
        return Err(PyValueError::new_err(
            "cells of one tissue differ under motion, a nonlinear gradient, concomitant fields or full pulses",
        ));
    }
    let amps = 3 * evolved * p.graph.held;
    let kept = |t: &Bound<'_, PyAny>, name: &str, dtype: &str, len: usize| match occupied {
        0 => Ok(0),
        _ => ptr(t, name, device, dtype, len),
    };
    if capacity == 0 {
        return Err(PyValueError::new_err("capacity must be 1 or more"));
    }
    let at = kept(at, "at", "int32", occupied)?;
    let (rep, of) = match &same {
        Some((rep, of)) => (
            ptr(rep, "rep", device, "int32", evolved)?,
            ptr(of, "of", device, "int32", occupied)?,
        ),
        None => (at, 0),
    };
    let (room, work_bytes) = room_and_work(p, n_coils, occupied, direct);
    let b = Buffers {
        maps,
        t2_prime: t2_prime.as_ref().map(map).transpose()?.unwrap_or(0),
        spread: spread
            .as_ref()
            .map(|t| ptr(t, "b0_spread_hz", device, "float32", 3 * n))
            .transpose()?
            .unwrap_or(0),
        coils: ptr(coils, "coil maps", device, "complex64", blocks * n)?,
        spins: spins
            .as_ref()
            .map(|t| ptr(t, "spins", device, "complex64", 2 * p.spin_kinds() * n))
            .transpose()?
            .unwrap_or(0),
        nodes: table("nodes", "float64", 4 * nodes)?,
        routes: table("routes", "int32", 4 * routes)?,
        route_b: table("route_b", "float32", routes)?,
        route_bt: table("route_bt", "float32", 6 * routes)?,
        chunks: table("chunks", "int32", steps.chunks.len())?,
        warp: warp
            .as_ref()
            .map(|t| ptr(t, "warp", device, "float32", count * 9 * n))
            .transpose()?
            .unwrap_or(0),
        samples: table("samples", "float64", 5 * samples)?,
        place: table("place", "float64", 9)?,
        keys: table(
            "keys",
            "float64",
            4 * p.graph.keys.iter().map(Vec::len).sum::<usize>(),
        )?,
        poses: table("poses", "float64", 12 * count)?,
        at,
        occupied,
        rep,
        evolved,
        of,
        amp: kept(amp, "amp", "complex64", capacity * amps)?,
        next: kept(next, "next", "complex64", amps)?,
        cycles: ptr(cycles, "cycles", device, "float64", n)?,
        coef: kept(coef, "coef", "float32", 4 * (capacity + 1) * evolved)?,
        work: at_least(buf(work, "work", device, Some("|u1"))?, work_bytes, "work")?,
        status: ptr(status, "status", device, "int32", 1)?,
        out: ptr(
            out,
            "out",
            device,
            "complex64",
            n_coils * p.program.samples(),
        )?,
    };
    py.detach(|| {
        let (prog, graph, grid) = (&p.program, &p.graph, &p.grid);
        let (poses, layers) = (&p.poses, p.layers.as_slice());
        let frame = (device, stream);
        cuda::play(
            prog,
            graph,
            steps,
            grid,
            poses,
            layers,
            frame,
            n_coils,
            capacity,
            readouts.as_deref(),
            room,
            &p.spin_of,
            b,
        )
    })
    .map_err(err)
}

/// Adds the engine's noise draws to `out` `(coil, sample)`; `std` holds one level per sample.
#[pyfunction]
fn gpu_sequence_noise(
    py: Python<'_>,
    device: i32,
    stream: u64,
    seed: u64,
    std: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let n_coils: usize = out.getattr("shape")?.get_item(0)?.extract()?;
    let n: usize = out.getattr("shape")?.get_item(1)?.extract()?;
    let std = ptr(std, "noise levels", device, "float32", n)?;
    let out = ptr(out, "out", device, "complex64", n_coils * n)?;
    py.detach(|| cuda::noise(n, (device, stream), n_coils, seed, std, out))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_sequence_tables, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_sequence_work, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_sequence_play, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_sequence_noise, m)?)
}
