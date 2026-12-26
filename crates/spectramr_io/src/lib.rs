//! spectramr_io: Rust data-plane kernels. Torch stays the numeric core; this library owns the
//! host-side work (file readers, loader manipulations, writers) and hands results back as
//! numpy/torch buffers. `core` (readers, writers), `rng` (seeds, streams), `sample` (arrays,
//! images, subjects, precision) and `kernels` (FFT, array math) are pure Rust; `py` is
//! the PyO3 binding layer over them.

pub mod backend;
pub mod batch;
pub mod coils;
pub mod collate;
pub mod core;
pub mod datasets;
pub mod degrade;
pub mod kernels;
pub mod manifest;
pub mod masks;
pub mod patient;
pub mod plan;
pub mod pulseq;
#[cfg(feature = "python")]
mod py;
pub mod rng;
pub mod sample;
pub mod sampling;
pub mod solvers;
pub mod splits;
pub mod transforms;
