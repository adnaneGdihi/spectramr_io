//! The gridding NUFFT on torch's device, stream and buffers, on the shared CUDA runtime
//! (`kernels::cuda`): cuFFT and NVRTC are the files `libs::init` opened, the driver is cudarc's.

pub mod dcf;
pub mod fft;
pub mod ops;
pub mod toeplitz;

pub use crate::backend::cuda::runtime::libs;
use crate::backend::cuda::runtime::rt::{self as cuda_rt, Module};
pub use crate::backend::cuda::runtime::rt::{Arg, Launch, require_libraries, rt};
use crate::core::error::Result;

pub(crate) static MODULE: Module = Module {
    name: "nufft.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/nufft_taps.cuh"),
        include_str!("kernels.cu")
    ),
    kernels: &[
        "nufft_taps",
        "nufft_apod",
        "nufft_scan_block",
        "nufft_scan_sums",
        "nufft_scan_add",
        "nufft_place",
        "nufft_sort",
        "nufft_pad",
        "nufft_crop",
        "nufft_interp",
        "nufft_spread_atomic",
        "nufft_spread_sorted",
    ],
};

/// The NUFFT kernels on `ordinal`, launched on torch's `stream`.
pub fn launch(ordinal: i32, stream: u64) -> Result<Launch> {
    Launch::new(&MODULE, ordinal, stream)
}

/// The current context and the device's primary context, as integers (interop evidence).
pub fn contexts(ordinal: i32) -> Result<(u64, u64)> {
    cuda_rt::contexts(&MODULE, ordinal)
}
