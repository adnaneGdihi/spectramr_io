//! CUDA binding of the saturation kernel (`--features cuda`): torch tensors checked for device,
//! contiguity, dtype and size. `spectramr_io.saturation_entries` owns the buffers; `gpu_init` must
//! run first.

use super::plane::err;
use super::saturation::PySpec;
use super::scanner_twin_cuda::ptr;
use crate::backend::cuda::saturation::{self as cuda, Buffers};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The float64 values `gpu_saturation_prepare` needs as scratch for `cells`.
#[pyfunction]
fn gpu_saturation_scratch(spec: &Bound<'_, PySpec>, cells: usize) -> usize {
    cuda::chunk(&spec.get().s, cells).1
}

/// `maps` as `SaturationSpec.prepare_cpu`; `table` is `SaturationSpec.flat` on the device.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_saturation_prepare(
    py: Python<'_>,
    spec: &Bound<'_, PySpec>,
    device: i32,
    stream: u64,
    table: &Bound<'_, PyAny>,
    maps: Vec<Bound<'_, PyAny>>,
    pools: &Bound<'_, PyAny>,
    scratch: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    status: &Bound<'_, PyAny>,
    cells: usize,
) -> PyResult<()> {
    let s = &spec.get().s;
    let names = ["t1_ms", "t2_ms", "pd", "ppm", "b0_hz", "b1_scale"];
    if maps.len() != names.len() {
        return Err(PyValueError::new_err(format!("maps must be {names:?}")));
    }
    let mut m = [0u64; 6];
    for (k, ((slot, t), name)) in m.iter_mut().zip(&maps).zip(names).enumerate() {
        let rows = if k < 4 { 1 } else { s.field_rows() };
        *slot = ptr(t, name, device, "float32", rows * cells)?;
    }
    let b = Buffers {
        spec: ptr(table, "table", device, "float64", s.flat().len())?,
        t1_ms: m[0],
        t2_ms: m[1],
        pd: m[2],
        ppm: m[3],
        b0_hz: m[4],
        b1: m[5],
        pools: ptr(pools, "pools", device, "float32", s.rows() * cells)?,
        scratch: ptr(
            scratch,
            "scratch",
            device,
            "float64",
            cuda::chunk(s, cells).1,
        )?,
        out: ptr(out, "out", device, "float32", s.images.len() * cells)?,
        status: ptr(status, "status", device, "int32", 1)?,
    };
    py.detach(|| cuda::prepare((device, stream), s, cells, &b))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_saturation_scratch, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_saturation_prepare, m)?)
}
