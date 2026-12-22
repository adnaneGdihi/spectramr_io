//! Lane: splitting and primal-dual algorithms (PDHG, ADMM, Condat-Vu, POGM, LSQR, POCS, and total variation). No method yet.
//!
//! `Takes::AnyPair` algorithms are written over [`Split`](super::reg::Split) lists,
//! `&mut [&mut dyn Split<S>]`. POCS is one loop over `&mut [&mut dyn Prox<S>]`: a projection is the
//! prox of an indicator, whose `value` is 0 and whose step is unread.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/splitting.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::space::Space;
use super::space_cpu::CpuSpace;

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {}

impl Ops for CpuSpace<'_> {}

super::methods::methods! {}
