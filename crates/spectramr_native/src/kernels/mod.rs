//! Numeric kernels of the data plane (SPEC-DATA-PLANE-001 §4), pure Rust on slices.

pub mod conv;
pub mod fft;
pub mod interp;
pub mod linalg;
pub mod math;
pub mod norm;
pub mod select;

#[cfg(test)]
mod tests_boundary;
