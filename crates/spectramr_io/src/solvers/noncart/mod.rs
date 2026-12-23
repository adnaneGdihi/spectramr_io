//! Lane: non-Cartesian and multislice operators (SENSE over the NUFFT, its Toeplitz normal operator, SMS). No method yet.
//!
//! An operator without a closed bound returns `false` from `Operator::bound`, and the runner takes
//! the power iteration with its margin. Samples off the grid need a length of their own in
//! `space::Coils::data` and their shape in `solvers/call.py`; the trajectory is an array of the row.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/noncart.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::space::Space;
use super::space_cpu::CpuSpace;

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {}

impl Ops for CpuSpace<'_> {}

super::methods::methods! {}
