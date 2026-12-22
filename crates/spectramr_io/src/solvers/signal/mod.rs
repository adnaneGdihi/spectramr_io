//! Lane: signal models (pixelwise fits, dictionary matching, model-based reconstruction). No method
//! yet.
//!
//! A signal model is an [`ops::NonlinOp`](super::ops::NonlinOp) from parameter maps to the images
//! along the `coupled` axes. A pixelwise fit inverts it on an image series (`input_domain: Image`),
//! model-based reconstruction composes it with an encoding operator, and dictionary matching reads
//! a `dictionary` array in chunks. Echo times, flip angles, b-values and the like are `arrays` of
//! the row; parameter maps are `outputs` with `real: true`.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/signal.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::space::Space;
use super::space_cpu::CpuSpace;

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {}

impl Ops for CpuSpace<'_> {}

super::methods::methods! {}
