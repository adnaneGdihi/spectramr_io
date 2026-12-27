//! The backend operations of `pruno` ([`super::pruno`]) beyond those of `calib`.
//!
//! `A` holds the calibration windows, `A[r][t, c] = y_c(r + t)`, and its null vectors `n` give
//! `sum_{t,c} n[t, c] y_c(r + t) = 0`. With `P` the projector onto them, `sum_n ||N y||^2` is
//! `y^H M y`, `M` a pixelwise `coils x coils` matrix in image space whose kernel is the sum of
//! `P` over equal tap differences.

use super::calib::{self, Calib};
use crate::core::error::Result;
use crate::solvers::lowrank::Mirror;
use crate::solvers::lowrank::dense::Dense;

pub trait Ops: calib::Ops + Mirror {
    /// Whether many inverses of one matrix are cheaper than its decomposition.
    const PARALLEL_INVERSES: bool = false;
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
    /// `gram[(t, a), (t', b)] = scale corr[b][a][centre + t' - t]` for the taps `t` of the window
    /// and the `(coils, coils, h, w)` planes of `corr`, added to `gram` with `add`.
    fn circulant_gram(
        &self,
        c: &Calib,
        scale: f64,
        corr: &Self::Vector,
        add: bool,
        gram: &mut Self::Mat,
    ) -> Result<()>;
    /// `d = (1 + max(w, 0) / (e top))^-q`, 1 for an item whose `top` is 0.
    fn power_gains(
        &self,
        w: &Self::Real,
        top: &Self::Scalars,
        e: f64,
        q: f64,
        d: &mut Self::Real,
    ) -> Result<()>;
    /// `out = sum_j w_j e_j top (gram + e_j top I)^-1` over the `shifts (e_j, w_j)` by Cholesky
    /// factorisations, `sum_j w_j I` for an item whose `top` is 0 and NaN for one that is not
    /// positive definite. The lower triangle of `gram` is read. Both `scratch` stacks hold the
    /// items' matrices of as many shifts as are to run side by side.
    fn shifted_inverses(
        &self,
        work: &<Self as Dense>::Work,
        gram: &<Self as Dense>::Mat,
        top: &Self::Scalars,
        shifts: &[(f64, f64)],
        scratch: (&mut <Self as Dense>::Mat, &mut <Self as Dense>::Mat),
        out: &mut <Self as Dense>::Mat,
    ) -> Result<()>;
    /// The kernels [`Ops::null_kernels`] makes of its projector, of the Hermitian `p (u, u)`.
    /// `narrow` is scratch of `u^2` elements.
    fn difference_kernels(
        &self,
        c: &Calib,
        p: &<Self as Dense>::Mat,
        narrow: &mut Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
}
