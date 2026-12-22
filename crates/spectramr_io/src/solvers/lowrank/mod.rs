//! Lane: low-rank and multi-frame regularisers (nuclear norm, locally low rank, L + S, joint sparsity, subspace models). No method yet.
//!
//! A row here names its `coupled` axes; a regulariser is built with the
//! [`Grid`](super::space::Grid) and reads an item's vector as `(frames, h, w)`, `frames` running
//! over all of them (`Inputs::axes` holds the extent of each). L + S stacks its
//! two images in one vector of `2 n`, with an operator that adds them. A subspace operator maps
//! `K` coefficient images to `frames` images inside `forward`, so its `image_len` is not the
//! grid's.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/lowrank.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::space::Space;
use super::space_cpu::CpuSpace;

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {}

impl Ops for CpuSpace<'_> {}

super::methods::methods! {}
