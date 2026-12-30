//! Numeric kernels of the data plane (SPEC-DATA-PLANE-001 §4), pure Rust on slices.

pub mod alloc;
pub mod backend;
pub mod bloch;
pub mod conv;
pub mod epg;
pub mod fft;
pub mod haar;
pub mod interp;
pub mod linalg;
pub mod math;
#[cfg(feature = "mkl")]
pub mod mkl;
pub mod norm;
pub mod nufft;
pub mod parcels;
pub mod philox;
pub mod repetition;
pub mod saturation;
pub mod scanner_twin;
pub mod select;
pub mod sequence;
pub mod shift;
pub mod simd;
pub mod streamline;
pub mod svd;
mod svd_netlib;
pub mod synth;
pub mod wavelet;
pub mod window;

/// Gyromagnetic ratio of protons over two pi, MHz/T. The CUDA sources repeat it, and `spectramr_io.nuclei` holds it for
/// Python; `tests/test_nuclei.py` compares the three.
pub const GAMMA_MHZ_T: f64 = 42.577;

#[cfg(test)]
mod tests_bloch;
#[cfg(test)]
mod tests_boundary;
#[cfg(test)]
mod tests_epg;
#[cfg(test)]
mod tests_haar;
