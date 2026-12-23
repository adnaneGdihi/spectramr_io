//! The backend operations of `pruno` ([`super::pruno`]) beyond those of `calib`.
//!
//! `A` holds the calibration windows, `A[r][t, c] = y_c(r + t)`, and its null vectors `n` give
//! `sum_{t,c} n[t, c] y_c(r + t) = 0`. With `P` the projector onto them, `sum_n ||N y||^2` is
//! `y^H M y`, `M` a pixelwise `coils x coils` matrix in image space whose kernel is the sum of
//! `P` over equal tap differences.

use super::calib::{self, Calib};
use crate::core::error::Result;
use crate::solvers::lowrank::Mirror;

pub trait Ops: calib::Ops + Mirror {
    /// For coils `[y, conj mirrored y]` (AC-LORAKS): `G + conj(swapped G)` in place, the swap of
    /// the two halves of the coils within every tap.
    fn mirror_gram(&self, c: &Calib, gram: &mut Self::Wide) -> Result<()>;
    /// The scratch of [`Ops::null_kernels`] for systems of `u` unknowns.
    fn null_scratch(&self, u: usize) -> Result<Self::Wide>;
    /// For every item: the eigenvectors of `gram (u, u)` whose eigenvalue is under
    /// `rcond^2` times the largest span `P`, and `out[a][b]` at the plane position `centre - d`
    /// is `sum_{t - t' = d} P[(t, a), (t', b)]`. An item without a null vector gets NaN.
    fn null_kernels(
        &self,
        c: &Calib,
        rcond: f64,
        gram: &Self::Wide,
        scratch: &mut Self::Wide,
        out: &mut Self::Vector,
    ) -> Result<()>;
}
