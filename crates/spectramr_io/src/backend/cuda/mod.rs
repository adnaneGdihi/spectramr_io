//! The CUDA backend: the shared runtime (NVRTC modules, cuFFT plans, pinned staging) and the
//! device bodies of the degrade stage, the stage transforms, the NUFFT and the power-iteration
//! coil maps.

pub mod degrade;
pub mod nufft;
pub mod power_iter;
pub mod runtime;
pub mod transforms;
