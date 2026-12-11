//! The CUDA runtime the device kernels share (`--features cuda`): cuFFT and NVRTC opened from
//! torch's files (`libs`), per-source NVRTC modules launched on torch's stream (`rt`) and
//! work-area cuFFT plans (`plan`). torch owns every buffer and the stream.

pub mod libs;
pub mod plan;
pub mod rt;
pub mod staging;
