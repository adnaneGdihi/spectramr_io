//! The CUDA backend: the shared runtime (NVRTC modules, cuFFT plans, pinned staging) and the
//! device bodies of the degrade stage, the stage transforms, the NUFFT, the reorient gather and the
//! power-iteration coil maps.

pub mod degrade;
pub mod nex;
pub mod noisefit;
pub mod nufft;
pub mod power_iter;
pub mod reorient;
pub mod runtime;
pub mod transforms;
pub mod window;
