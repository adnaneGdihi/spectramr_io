//! The CUDA backend: the shared runtime (NVRTC modules, cuFFT plans, pinned staging) and the
//! device bodies of the degrade stage, the stage transforms and the NUFFT.

pub mod degrade;
pub mod noisefit;
pub mod nufft;
pub mod runtime;
pub mod transforms;
