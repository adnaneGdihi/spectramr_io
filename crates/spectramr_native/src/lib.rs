//! spectramr_native: Rust data-plane kernels. Torch stays the numeric core; this library owns the
//! host-side work (file readers, loader manipulations, writers) and hands results back as
//! numpy/torch buffers. `core` is pure Rust; `py` is the PyO3 binding layer over it.

pub mod core;
#[cfg(feature = "python")]
mod py;
