//! Lane: nonlinear inversion (NLINV). The model is an
//! [`ops::NonlinOp`](super::ops::NonlinOp) whose linearisation `algo::irgnm` solves by the generic
//! `cg`; the outputs are the image and the coil maps.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/nonlinear.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::space::Space;
use crate::core::error::Result;

pub mod model;
pub mod nlinv;
mod ops_cpu;

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {
    /// `y[from..]`: `len` elements of each item from `x[item][from..]` to `y[item][to..]`.
    fn part(
        &self,
        x: (&Self::Vector, usize),
        y: (&mut Self::Vector, usize),
        len: usize,
    ) -> Result<()>;
    /// `x *= sqrt(Re p)`, or `/=` (0 where `p` is 0), `p` one plane per item repeated over `x`.
    fn rss(&self, p: &Self::Vector, divide: bool, x: &mut Self::Vector) -> Result<()>;
    /// `y = conj(x)`.
    fn conj(&self, x: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `basis[slot] = r / sqrt(size2)` for each item, 0 where `size2` is 0: `basis` holds
    /// vectors of `r`'s length, `slot` after `slot`.
    fn keep(
        &self,
        r: &Self::Vector,
        size2: &Self::Scalars,
        basis: (&mut Self::Vector, usize),
    ) -> Result<()>;
    /// Block Gram-Schmidt: all `c = V^H r` over the first `k` vectors of `basis` in one pass, then
    /// `r -= V c`, on the items of `active`. `coef` is scratch of two float64 per vector.
    fn remove(
        &self,
        basis: (&Self::Vector, usize),
        active: &Self::Scalars,
        r: &mut Self::Vector,
        coef: &mut Self::Vector,
    ) -> Result<()>;
}

/// The methods of this list.
pub static SOLVERS: &[&super::meta::SolverMeta] = &[&nlinv::NLINV];

/// Solves with `name` of this list.
pub fn run<S: super::Backend>(
    _: &str,
    s: &S,
    i: super::methods::Inputs<S>,
    p: &super::params::Params,
    out: &mut [S::Vector],
    rec: &super::methods::Record<S>,
) -> Result<()> {
    nlinv::run(s, i, p, out, rec)
}

#[cfg(test)]
mod tests;
