//! Lane: Krylov methods, fixed and stochastic iterations beside CG and FISTA.
//!
//! [`lsmr_sense`], [`minres_sense`] and [`chebyshev_sense`] solve the problem of `cg_sense`.
//! GMRES ([`gmres`]) and BiCGSTAB ([`bicgstab`]) are for the two square systems here that are not
//! Hermitian, [`spirit_square`] and [`sense_b0_square`].
//!
//! [`blocks`] cuts the coils into blocks for block Kaczmarz, the stochastic primal-dual method and
//! the ordered-subset gradient.
//!
//! The backend operations are [`Ops`], here for the host (`ops_cpu.rs`) and in
//! `backend/cuda/solvers/krylov.rs` for CUDA.

use super::algo::stop::Gate;
use super::methods::cg_sense::{Apply, Start};
use super::nonlinear;
use super::params::Params;
use super::space::Space;
use crate::core::error::Result;
use num_complex::Complex;
use sense_b0_square::{bicgstab_sense_b0, gmres_sense_b0};
use spirit_square::{bicgstab_spirit, gmres_spirit};

pub mod bands;
mod bands_cpu;
mod bicgstab;
mod blocks;
mod chebyshev_sense;
mod gmres;
mod kaczmarz_sense;
mod lbfgs;
mod lsmr_sense;
mod minres_sense;
mod ops_cpu;
mod os_l1_wavelet;
mod prox_newton_l1_wavelet_tv;
mod sense_b0_square;
mod small;
mod spdhg_tv_sense;
mod spirit_square;
mod vdamp;

/// A solve of `N x = b` from `x`, for the rows that share a system.
type Solve<S> = fn(
    &S,
    &Params,
    &mut Apply<S>,
    &<S as Space>::Vector,
    Start<<S as Space>::Vector>,
) -> Result<Gate<S>>;

/// An operation on the complex numbers of [`Ops::ratio`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Ratio {
    Mul = 0,
    /// 0 where the quotient is not finite.
    Div = 1,
}

impl Ratio {
    /// `op(a, b)`, or 0 when `gate` is 0.
    fn apply(self, a: Complex<f64>, b: Complex<f64>, gate: f64) -> Complex<f64> {
        let v = match self {
            Ratio::Mul => a * b,
            Ratio::Div => a * b.conj() / b.norm_sqr(),
        };
        match gate != 0.0 && v.is_finite() {
            true => v,
            false => Complex::new(0.0, 0.0),
        }
    }
}

/// What this lane needs from a backend beyond `nonlinear::Ops`.
pub trait Ops: nonlinear::Ops {
    /// Float64 values per item that the backend's own kernels write. A complex number is two of
    /// them.
    type Small;

    /// `len` zeros per item. Setup only: it takes a buffer.
    fn small(&self, len: usize) -> Result<Self::Small>;
    fn clear(&self, h: &mut Self::Small) -> Result<()>;
    /// `out = x^H y`.
    fn cdot(&self, x: &Self::Vector, y: &Self::Vector, out: &mut Self::Small) -> Result<()>;
    /// `out = op(a, b)` where `gate` is not 0, else 0.
    fn ratio(
        &self,
        op: Ratio,
        ab: (&Self::Small, &Self::Small),
        gate: &Self::Scalars,
        out: &mut Self::Small,
    ) -> Result<()>;
    /// `y += k c x`.
    fn add_times(
        &self,
        c: (f64, &Self::Small),
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    /// `y = x + c y`.
    fn follow(&self, c: &Self::Small, x: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// Step `k >= 1` of Arnoldi's iteration of `m` steps: `w = N v_{k-1}` made orthogonal to the
    /// `k` vectors of `basis` twice, its coefficients added to column `k - 1` of `h`
    /// (`2 (m + 1) m` values), its norm below them and `w / ||w||` at `k` in `basis`. `spare`
    /// holds `2 m` values; `norm2` gets `||w||^2`. An item that is not active is not projected.
    fn orthogonalise(
        &self,
        basis: (&mut Self::Vector, usize),
        m: usize,
        w: &mut Self::Vector,
        h_spare: (&mut Self::Small, &mut Self::Small),
        active_norm2: (&Self::Scalars, &Self::Scalars),
    ) -> Result<()>;
    /// `y = argmin ||beta e_1 - H y||` with `beta^2 = norm2`, 0 for an item that is not active.
    /// `h` is overwritten; `y` holds `2 (m + 1)` values.
    fn least_squares(
        &self,
        m: usize,
        norm2_active: (&Self::Scalars, &Self::Scalars),
        h: &mut Self::Small,
        y: &mut Self::Small,
    ) -> Result<()>;
    /// `x += sum_j y_j v_j` over the first `m` vectors of `basis`, on the items of `active`.
    fn accumulate(
        &self,
        basis: (&Self::Vector, usize),
        y: &Self::Small,
        active: &Self::Scalars,
        x: &mut Self::Vector,
    ) -> Result<()>;
}

super::methods::methods! {
    lsmr_sense, minres_sense, chebyshev_sense,
    gmres_spirit, bicgstab_spirit, gmres_sense_b0, bicgstab_sense_b0,
    kaczmarz_sense, spdhg_tv_sense, os_l1_wavelet, lbfgs, prox_newton_l1_wavelet_tv, vdamp,
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_newton;
