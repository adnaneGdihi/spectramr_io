//! CUDA binding of the trajectory and density builders (`--features cuda`): the device twin of
//! `nufft_trajectory`, written into torch's buffers on its stream with no host build or upload.
//! `data_ptr()` integers plus torch's ordinal and `cuda_stream`; `spectramr_io.traj` owns the
//! tensors (`spectramr_io.masks.trajectory`) and `gpu.init` must have run. The result is bitwise
//! the host's.

use super::super::plane::err;
use super::request::nufft_spec;
use crate::backend::cuda::traj::{self, Request};
use crate::masks::spec::Spec;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn request(spec: &Spec) -> PyResult<Request> {
    Ok(match *spec {
        Spec::Radial {
            per,
            spokes,
            golden,
        } => Request::Radial {
            per,
            spokes,
            golden,
        },
        Spec::Spiral {
            arms,
            turns,
            per,
            golden,
        } => Request::Spiral {
            arms,
            turns,
            per,
            golden,
        },
        Spec::Epi { h, w, accel } => Request::Epi { h, w, accel },
        _ => {
            return Err(PyValueError::new_err(
                "the golden orderings are not NUFFT trajectories; the device builds radial, \
                 spiral and epi",
            ));
        }
    })
}

/// `nufft_trajectory(kind, height, width, params)` built on the device into `traj_dst` (`(2, N)`
/// float32) and `dcf_dst` (`(N,)`), `N` from `nufft_trajectory_len`.
#[pyfunction]
#[pyo3(signature = (device, stream, kind, height, width, traj_dst, dcf_dst, params=None))]
#[allow(clippy::too_many_arguments)]
fn traj_cuda_build(
    py: Python<'_>,
    device: i32,
    stream: u64,
    kind: &str,
    height: usize,
    width: usize,
    traj_dst: u64,
    dcf_dst: u64,
    params: Option<Bound<'_, PyDict>>,
) -> PyResult<()> {
    let req = request(&nufft_spec(kind, height, width, params.as_ref())?)?;
    py.detach(|| traj::build(device, stream, &req, traj_dst, dcf_dst))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(traj_cuda_build, m)?)
}
