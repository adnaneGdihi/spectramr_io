//! The CUDA runtime the device kernels share (`--features cuda`): cuFFT and NVRTC opened from
//! torch's files (`libs`), per-source NVRTC modules launched on torch's stream (`rt`) and
//! work-area cuFFT plans (`plan`) and one pinned cuBLAS handle per device (`cublas`). torch owns
//! every buffer and the stream.

pub mod common;
pub mod cubin_cache;
pub mod cublas;
mod cufft;
pub mod driver;
mod driver_cuda;
mod extent;
pub mod libs;
pub mod params;
pub mod plan;
pub mod rt;
pub mod staging;
