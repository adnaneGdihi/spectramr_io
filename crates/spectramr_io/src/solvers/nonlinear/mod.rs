//! Lane: partial Fourier, structured low rank, nonlinear inversion (homodyne, POCS-PF, SAKE, LORAKS, NLINV, ENLIVE, JSENSE). No method yet.
//!
//! NLINV needs a nonlinear operator: a trait here with `apply(x)`, `jvp(x, d)` and `vjp(x, r)`,
//! whose linearisation at `x` is an [`Operator`](super::ops::Operator) for the generic `cg`. Its
//! `output_domain` is `ImageAndCoils`: the images, then the coil maps.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/nonlinear.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::space::Space;
use super::space_cpu::CpuSpace;

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {}

impl Ops for CpuSpace<'_> {}

super::methods::methods! {}
