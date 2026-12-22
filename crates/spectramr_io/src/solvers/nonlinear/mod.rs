//! Lane: partial Fourier, structured low rank, nonlinear inversion (homodyne, POCS-PF, SAKE, LORAKS, NLINV, ENLIVE, JSENSE). No method yet.
//!
//! NLINV is an [`ops::NonlinOp`](super::ops::NonlinOp) whose linearisation is solved by the generic
//! `cg`. Its `outputs` are the image and the coil maps.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/nonlinear.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::space::Space;
use super::space_cpu::CpuSpace;

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {}

impl Ops for CpuSpace<'_> {}

super::methods::methods! {}
