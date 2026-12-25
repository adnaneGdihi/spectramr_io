//! CUDA binding of the patient sampler (`--features cuda`): CUDA tensors read through
//! `__cuda_array_interface__`, sizes checked against the grid. `gpu_init` must run first.

use super::super::backend::cuda::patient::{self as cuda, Buffers};
use super::super::patient::render::Grid;
use super::super::patient::{shape::ROW, tissue, values};
use super::cuda_arg::{buf, typestr_of};
use super::plane::err;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_patient_render(
    py: Python<'_>,
    device: i32,
    stream: u64,
    rows: &Bound<'_, PyAny>,
    warp: [f64; 6],
    table: &Bound<'_, PyAny>,
    cells: (usize, usize),
    step: (f64, f64),
    origin: (f64, f64),
    z: f64,
    maps: &Bound<'_, PyAny>,
    labels: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let grid = Grid {
        cells,
        step,
        origin,
        z,
    };
    let [f64s, f32s, u8s] = ["float64", "float32", "uint8"].map(typestr_of);
    let f32s = f32s?;
    let rows = buf(rows, "rows", device, Some(&f64s?))?;
    let table = buf(table, "table", device, Some(&f32s))?;
    let maps = buf(maps, "maps", device, Some(&f32s))?;
    let labels = buf(labels, "labels", device, Some(&u8s?))?;
    let want = [
        (
            "table",
            table.bytes,
            4 * tissue::N_STATE * tissue::N_TISSUE * values::COLS,
        ),
        ("maps", maps.bytes, 4 * 6 * grid.len()),
        ("labels", labels.bytes, grid.len()),
    ];
    for (name, got, need) in want {
        if got != need {
            return Err(PyValueError::new_err(format!(
                "{name}: {got} bytes, the grid needs {need}"
            )));
        }
    }
    if rows.bytes % (8 * ROW) != 0 {
        return Err(PyValueError::new_err(
            "rows: not a whole number of scene rows",
        ));
    }
    let nrow = rows.bytes / (8 * ROW);
    let b = Buffers {
        rows: rows.ptr,
        table: table.ptr,
        maps: maps.ptr,
        labels: labels.ptr,
    };
    py.detach(|| cuda::render((device, stream), nrow, warp, &grid, &b))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_patient_render, m)?)
}
