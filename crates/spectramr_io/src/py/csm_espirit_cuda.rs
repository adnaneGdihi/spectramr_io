//! CUDA binding of the calibrated ESPIRiT coil maps (`--features cuda`): the k-space, output and
//! workspace tensors plus torch's ordinal and `cuda_stream`, over the ESPIRiT stage's kernels.
//! Each tensor is checked here for device, dtype, contiguity and size. `gpu.init()` must run
//! first.

use super::cuda_arg::{buf, c64, exact, record_of, workspace as work};
use super::plane::err;
use crate::backend::cuda::power_iter as cuda;
use crate::coils::calibrated::{Calibrated, Method};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn calibrated(
    acs: (usize, usize),
    kernel_size: usize,
    eigen_threshold: f64,
    eps: f64,
) -> Calibrated {
    Calibrated {
        method: Method::Espirit,
        acs,
        log_scaled: false,
        kernel_size,
        eigen_threshold,
        eps,
    }
}

/// Workspace bytes of the ESPIRiT maps of complex64 `shape` `(B, C, H, W)` k-space.
#[pyfunction]
#[pyo3(signature = (shape, device, acs_size=(24, 24), kernel_size=6, eigen_threshold=0.95))]
fn gpu_csm_espirit_workspace(
    shape: [usize; 4],
    device: i32,
    acs_size: (usize, usize),
    kernel_size: usize,
    eigen_threshold: f64,
) -> PyResult<usize> {
    let cal = calibrated(acs_size, kernel_size, eigen_threshold, 1e-8);
    cuda::espirit_workspace(shape, &cal, device).map_err(err)
}

/// `estimate_smaps_calibrated(..., method="espirit")` on the linear complex64 device k-space at
/// `kspace` into `out`, unit coil RSS, enqueued on `stream`; never synchronises. `record` is
/// `gpu_status.reserve`'s `(tensor, op id, call id)`: the per-slice data checks of the stage fold
/// into it. The workspace is [`gpu_csm_espirit_workspace`]'s. `raw`, `(sigma_threshold,
/// max_n_keep, phase_ref_coil)`, leaves the soft-weighted maps unnormalised (`eps` unread) and
/// `subspace`, `(null_projector (B, H, W, C, C) complex64, leading, second (B, H, W) float32)`,
/// is filled with them.
#[pyfunction]
#[pyo3(signature = (device, stream, kspace, out, shape, workspace, record, acs_size=(24, 24), kernel_size=6, eigen_threshold=0.95, eps=1e-8, raw=None, subspace=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_csm_espirit(
    py: Python<'_>,
    device: i32,
    stream: u64,
    kspace: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: [usize; 4],
    workspace: &Bound<'_, PyAny>,
    record: (Bound<'_, PyAny>, i32, i32),
    acs_size: (usize, usize),
    kernel_size: usize,
    eigen_threshold: f64,
    eps: f64,
    raw: Option<(f64, Option<usize>, usize)>,
    subspace: Option<(Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>)>,
) -> PyResult<()> {
    let cal = calibrated(acs_size, kernel_size, eigen_threshold, eps);
    let record = record_of(Some(record), device)?;
    let bytes = shape.iter().product::<usize>() * 8;
    let kspace = c64(kspace, "kspace", device, bytes)?;
    let out = c64(out, "out", device, bytes)?;
    let ws = work(workspace, device)?;
    let sub = match &subspace {
        None => None,
        Some((n, l, s)) => {
            if raw.is_none() {
                return Err(PyValueError::new_err("subspace outputs come with raw maps"));
            }
            let [b, c, h, w] = shape;
            let px = b * h * w * 4;
            Some([
                c64(n, "null_projector", device, bytes * c)?,
                exact(buf(l, "leading", device, Some("<f4"))?, px, "leading")?,
                exact(buf(s, "second", device, Some("<f4"))?, px, "second")?,
            ])
        }
    };
    let raw = raw.map(|(sigma_threshold, max_n_keep, phase_ref_coil)| cuda::Raw {
        sigma_threshold,
        max_n_keep,
        phase_ref_coil,
        subspace: sub,
    });
    let at = (device, stream);
    py.detach(|| cuda::espirit_device((kspace, out), shape, &cal, raw.as_ref(), at, ws, record))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_csm_espirit_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_csm_espirit, m)?)
}
