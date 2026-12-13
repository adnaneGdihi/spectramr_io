//! The CUDA backend: the shared runtime (NVRTC modules, cuFFT plans, pinned staging) and the
//! device bodies of the degrade stage, the stage transforms, the NUFFT and the reorient gather.

pub mod degrade;
pub mod nex;
pub mod noisefit;
pub mod nufft;
pub mod reorient;
pub mod runtime;
pub mod transforms;
pub mod window;
