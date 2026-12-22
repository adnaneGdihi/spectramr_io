//! Lane: k-space calibration (GRAPPA, SPIRiT).
//!
//! These methods have two phases: `calib` fits weights on a calibration block (windows, Gram matrix
//! in complex128, regularised Hermitian solve), and the weights are then applied once (GRAPPA) or
//! become an [`Operator`](super::ops::Operator) `G - I` for `cg` (SPIRiT). Their
//! `output_domain` is `Kspace`, which sizes the result as coil data. The calibration block comes
//! from the mask, or from an input array of its own added to `methods::Inputs`.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/kspace.rs`; see
//! `solvers/mod.rs` for how a part is added.

pub mod calib;
mod calib_cpu;
pub mod geometry;
mod grappa;
#[cfg(test)]
mod tests;

pub use calib::Ops;

super::methods::methods! { grappa }
