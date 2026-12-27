//! CUDA binding of the patient sampler (`--features cuda`): CUDA tensors read through
//! `__cuda_array_interface__`, sizes checked against the grid. `gpu_init` must run first.

use super::super::backend::cuda::patient::{self as cuda, Buffers, growth};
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
    heads: &Bound<'_, PyAny>,
    table: &Bound<'_, PyAny>,
    cells: (usize, usize),
    step: (f64, f64),
    origin: (f64, f64),
    maps: &Bound<'_, PyAny>,
    labels: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let grid = Grid {
        cells,
        step,
        origin,
        z: 0.0,
    };
    let [f64s, f32s, u8s] = ["float64", "float32", "uint8"].map(typestr_of);
    let f32s = f32s?;
    let f64s = f64s?;
    let rows = buf(rows, "rows", device, Some(&f64s))?;
    let heads = buf(heads, "heads", device, Some(&f64s))?;
    let scenes = heads.bytes / (8 * 7);
    let table = buf(table, "table", device, Some(&f32s))?;
    let maps = buf(maps, "maps", device, Some(&f32s))?;
    let labels = buf(labels, "labels", device, Some(&u8s?))?;
    let want = [
        (
            "table",
            table.bytes,
            4 * tissue::N_STATE * tissue::N_TISSUE * values::COLS,
        ),
        ("heads", heads.bytes, 8 * 7 * scenes.max(1)),
        ("maps", maps.bytes, 4 * 6 * grid.len() * scenes),
        ("labels", labels.bytes, grid.len() * scenes),
    ];
    for (name, got, need) in want {
        if got != need {
            return Err(PyValueError::new_err(format!(
                "{name}: {got} bytes, the grid needs {need}"
            )));
        }
    }
    if !rows.bytes.is_multiple_of(8 * ROW * scenes) {
        return Err(PyValueError::new_err(
            "rows: not a whole number of rows for every scene",
        ));
    }
    let nrow = rows.bytes / (8 * ROW * scenes);
    let b = Buffers {
        rows: rows.ptr,
        heads: heads.ptr,
        table: table.ptr,
        maps: maps.ptr,
        labels: labels.ptr,
    };
    py.detach(|| cuda::render((device, stream), (scenes, nrow), &grid, &b))
        .map_err(err)
}

/// `rate`, and optionally `rate_u`, `gain` and `crowding`, one float32 per cell.
type FieldTensors<'py> = (
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
);

/// `(rate, rate_u, f, g)` of a law over `u`.
type LawTensors<'py> = (
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

#[pyfunction]
#[pyo3(signature = (device, stream, density, scratch, cy, cx, cz, dims, n, dt, rho, kill, gain,
                    crowding, zsteps, fields=None, law=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_patient_growth(
    py: Python<'_>,
    device: i32,
    stream: u64,
    density: &Bound<'_, PyAny>,
    scratch: &Bound<'_, PyAny>,
    cy: &Bound<'_, PyAny>,
    cx: &Bound<'_, PyAny>,
    cz: Option<&Bound<'_, PyAny>>,
    dims: (usize, usize, usize),
    n: usize,
    dt: f64,
    rho: f64,
    kill: bool,
    gain: f64,
    crowding: f64,
    zsteps: usize,
    fields: Option<FieldTensors<'_>>,
    law: Option<LawTensors<'_>>,
) -> PyResult<()> {
    let f32s = typestr_of("float32")?;
    let (nz, ny, nx) = dims;
    let sized = |obj: &Bound<'_, PyAny>, name: &str, cells: usize| {
        let b = buf(obj, name, device, Some(&f32s))?;
        if b.bytes != 4 * cells || cells == 0 {
            return Err(PyValueError::new_err(format!(
                "{name}: {} bytes, {dims:?} needs {}",
                b.bytes,
                4 * cells
            )));
        }
        Ok(b.ptr)
    };
    let layers = match (cz, zsteps) {
        (_, 0) => 0,
        (Some(cz), _) => sized(cz, "cz", nz.saturating_sub(1) * ny * nx)?,
        (None, _) => return Err(PyValueError::new_err("zsteps without cz")),
    };
    let law = match law {
        None => None,
        Some((rate, rate_u, f, g)) => {
            let table = buf(&f, "f", device, Some(&f32s))?;
            let n = table.bytes / 4;
            if n < 2 {
                return Err(PyValueError::new_err(
                    "a law table needs at least two values",
                ));
            }
            Some(growth::Law {
                rate: sized(&rate, "rate", nz * ny * nx)?,
                rate_u: rate_u.map_or(Ok(0), |f| sized(&f, "rate_u", nz * ny * nx))?,
                f: table.ptr,
                g: sized(&g, "g", n)?,
                n,
            })
        }
    };
    let b = growth::Buffers {
        law,
        density: sized(density, "density", nz * ny * nx)?,
        scratch: sized(scratch, "scratch", nz * ny * nx)?,
        cy: sized(cy, "cy", nz * ny.saturating_sub(1) * nx)?,
        cx: sized(cx, "cx", nz * ny * nx.saturating_sub(1))?,
        cz: layers,
        fields: match fields {
            None => None,
            Some((rate, rate_u, gain, crowding)) => {
                if kill && (gain.is_none() || crowding.is_none()) {
                    return Err(PyValueError::new_err(
                        "treated fields need gain and crowding",
                    ));
                }
                let cell = |f: Option<Bound<'_, PyAny>>, name: &str| {
                    f.map_or(Ok(0), |f| sized(&f, name, nz * ny * nx))
                };
                Some(growth::Fields {
                    rate: sized(&rate, "rate", nz * ny * nx)?,
                    rate_u: cell(rate_u, "rate_u")?,
                    gain: cell(gain, "gain")?,
                    crowding: cell(crowding, "crowding")?,
                })
            }
        },
    };
    let steps = growth::Steps {
        dims,
        n,
        dt,
        rho,
        kill,
        gain,
        crowding,
        zsteps,
    };
    py.detach(|| growth::advance((device, stream), &steps, &b))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_patient_render, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_patient_growth, m)?)
}
