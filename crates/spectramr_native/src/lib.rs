//! spectramr_native: Rust data-plane kernels. Torch stays the numeric core; this library owns the
//! host-side work (file readers, loader manipulations, writers) and hands results back as
//! numpy/torch buffers. `core` (readers, writers), `rng` (seeds, streams), `sample` (arrays,
//! images, subjects, batches, precision) and `kernels` (FFT, array math) are pure Rust; `py` is
//! the PyO3 binding layer over them.

pub mod core;
pub mod kernels;
#[cfg(feature = "python")]
mod py;
pub mod rng;
pub mod sample;
pub mod sampling;
pub mod transforms;
