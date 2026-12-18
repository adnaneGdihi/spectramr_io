//! The one Python binding of `masks/`: families, line sets, timestep masks, the acquired-line
//! budget, repetition pairs, trajectories, SLE and Poisson-disc masks, all in the `_native._masks`
//! namespace that `spectramr_io.masks` serves. Masks are C-contiguous `uint8` (Poisson: bool)
//! written into the caller's array with the GIL released; an unknown name or key raises. Trajectory
//! requests are one `masks::spec::Spec`, read in a dialect named by `masks::names::Namespace`.
//! Poisson and the NUFFT trajectories are always built; the rest is the `parity` surface.

#[cfg(feature = "parity")]
mod budget;
#[cfg(any(feature = "parity", feature = "cuda"))]
mod device;
#[cfg(feature = "cuda")]
mod device_budget;
#[cfg(feature = "cuda")]
mod device_rest;
#[cfg(feature = "cuda")]
mod draw_cuda;
#[cfg(feature = "parity")]
mod families;
mod nufft;
mod poisson;
#[cfg(feature = "parity")]
mod rep;
mod request;
mod stream_host;
#[cfg(feature = "parity")]
mod timestep;
#[cfg(feature = "parity")]
mod traj;
#[cfg(feature = "cuda")]
mod traj_cuda;

use pyo3::prelude::*;

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "_masks")?;
    poisson::register(&m)?;
    nufft::register(&m)?;
    stream_host::register(&m)?;
    #[cfg(feature = "cuda")]
    draw_cuda::register(&m)?;
    #[cfg(feature = "cuda")]
    device_rest::register(&m)?;
    #[cfg(feature = "cuda")]
    traj_cuda::register(&m)?;
    #[cfg(any(feature = "parity", feature = "cuda"))]
    device::register(&m)?;
    #[cfg(feature = "parity")]
    {
        families::register(&m)?;
        timestep::register(&m)?;
        budget::register(&m)?;
        traj::register(&m)?;
        rep::register(&m)?;
    }
    parent.add_submodule(&m)
}
