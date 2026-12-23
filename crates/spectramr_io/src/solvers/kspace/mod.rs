//! Lane: k-space calibration (GRAPPA, SPIRiT, PRUNO, slice-GRAPPA, GROG). No method yet.
//!
//! These methods have two phases: `calib` fits weights on a calibration block (windows, Gram matrix
//! in complex128, regularised Hermitian solve), and the weights are then applied once (GRAPPA) or
//! become an [`Operator`](super::ops::Operator) `G - I` for `cg` (SPIRiT). Their
//! `outputs` are coil data, `[Coupled, Coils, Plane]`. The calibration block comes from the mask, or
//! from an array of the row.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/kspace.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::space::Space;
use super::space_cpu::CpuSpace;

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {}

impl Ops for CpuSpace<'_> {}

super::methods::methods! {}
