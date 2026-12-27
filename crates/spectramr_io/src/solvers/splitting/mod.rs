//! Lane: splitting and primal-dual algorithms (PDHG, Condat-Vu, ADMM, POGM, LSQR, POCS) and the
//! regularisers that need them (total variation, TGV).
//!
//! `Takes::AnyPair` algorithms are written over [`Term`](terms::Term) lists,
//! `&mut [&mut dyn Term<S>]`: a [`Split`](super::reg::Split) that can also be evaluated. POCS is
//! one loop over `&mut [&mut dyn Prox<S>]`: a projection is the prox of an indicator, whose
//! `value` is 0 and whose step is unread.
//!
//! Everything of the lane is in this directory and in `backend/cuda/solvers/splitting.rs`; see
//! `solvers/mod.rs` for how a part is added.

use super::space::{Coef, Corner, Lead, Space};
use crate::core::error::Result;

pub mod admm;
mod admm_data;
pub mod admm_solve;
mod condat_vu_tv;
mod cpu;
mod homodyne;
pub(super) mod joint_l1_wavelet;
pub mod lsqr;
pub(in crate::solvers) mod lsqr_sense;
pub mod moreau;
mod partial_fourier;
mod partial_output;
mod pc_cd_sparse;
mod pcg_sense;
pub mod pdhg;
pub(super) mod pocs;
pub(super) mod pocs_pf;
pub mod pogm;
mod pogm_l1_wavelet;
pub(in crate::solvers) mod primal_dual;
pub(in crate::solvers) mod shared;
mod split_bregman_tv;
pub mod terms;
pub mod tgv;
mod tgv_sense_pdhg;
pub mod tv;
pub(in crate::solvers) mod tv_common;
mod tv_sense_admm;
mod tv_sense_pdhg;

#[cfg(test)]
mod tests;

/// What a difference runs along: nothing (a block copy), the rows or the columns of a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Along {
    Block = 0,
    H = 1,
    W = 2,
}

/// `D` or `D^H` along one axis. `D` is the forward difference `x[i+1] - x[i]`, periodic, or with
/// `neumann` 0 at the last index; `D^H` is its adjoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stencil {
    pub along: Along,
    pub adjoint: bool,
    pub neumann: bool,
}

/// `y[cy] = x[cx]`, blocks of `m` elements made of `plane` planes.
pub(in crate::solvers) fn copy_block<S: Ops>(
    s: &S,
    plane: (usize, usize),
    m: usize,
    x: (&S::Vector, usize),
    y: (&mut S::Vector, usize),
) -> Result<()> {
    let op = Stencil {
        along: Along::Block,
        adjoint: false,
        neumann: false,
    };
    s.stencil(plane, m, op, (1.0, false), x, y)
}

/// What [`Ops::group`] does with the Euclidean norm `g` of an element's components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Group {
    /// Scale by `max(0, 1 - r / g)`.
    Soft = 0,
    /// Scale by `min(1, r / g)`.
    Clip = 1,
    /// `g` into the first component, 0 into the others.
    Norm = 2,
    /// Keep where `g > r`, else 0.
    Hard = 3,
    /// 1 where `g > r` and else 0 into the first component, 0 into the others.
    Count = 4,
}

/// A pointwise map of [`Ops::project`]; `p` is a vector of unit phasors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Set {
    Real = 0,
    /// Real and not negative.
    NonNeg = 1,
    /// `Re(x conj p) p`.
    Phase = 2,
    /// `|x| p`.
    Modulus = 3,
    /// `x / |x|`, 1 where `x` is 0.
    Phasor = 4,
    /// `1 / sqrt(Re x)`, 0 where `Re x` is not positive.
    InverseRoot = 5,
    /// `Re(x conj p)`, real.
    Demodulated = 6,
    /// `arg x`, real.
    Angle = 7,
}

/// The weights per k-space line of a partial-Fourier line mask, see [`partial_fourier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Lines {
    /// `0.5 + 0.5 cos(pi k / (w + 1))` for `|k| <= w`, else 0.
    Hann = 0,
    /// `clip(1 + sgn k / (w + 1), 0, 2)` on the sampled lines, `sgn` towards the longer side.
    Ramp = 1,
}

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {
    /// `y[cy] = k S x[cx]`, or `y[cy] += k S x[cx]` with `add`, on blocks of `m` elements per
    /// item: block `c` of a vector is `c * m .. (c + 1) * m` of every item. Planes are `(h, w)`.
    fn stencil(
        &self,
        plane: (usize, usize),
        m: usize,
        op: Stencil,
        k: (f64, bool),
        x: (&Self::Vector, usize),
        y: (&mut Self::Vector, usize),
    ) -> Result<()>;

    /// `x` is `comps` equal blocks per item; `op` on each element's components, outside `corner`
    /// of every plane.
    fn group(
        &self,
        r: Coef<Self::Scalars>,
        comps: usize,
        op: Group,
        plane: (usize, usize),
        corner: Corner,
        x: &mut Self::Vector,
    ) -> Result<()>;

    /// `out += a D^H D x` on whole planes, `D` the two forward differences.
    fn laplacian(
        &self,
        plane: (usize, usize),
        neumann: bool,
        a: Coef<Self::Scalars>,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;

    /// The weights `(lead, h, w)` of `kind` for the line mask along the rows (`along_h`) or the
    /// columns. Setup only: it takes a buffer.
    fn line_weights(
        &self,
        mask: (&Self::Weights, Lead),
        plane: (usize, usize),
        along_h: bool,
        kind: Lines,
    ) -> Result<Self::Weights>;

    /// `x / max(|x|, floor peak)` with each `(h, w)` plane's own peak `max |x|`; 0 where that is 0.
    fn floored_phasors(
        &self,
        floor: f64,
        plane: (usize, usize),
        x: &mut Self::Vector,
    ) -> Result<()>;

    /// `x = P(x)` element by element.
    fn project(&self, set: Set, p: Option<&Self::Vector>, x: &mut Self::Vector) -> Result<()>;
}

super::methods::methods! {
    tv_sense_pdhg, tv_sense_admm, split_bregman_tv, condat_vu_tv, pogm_l1_wavelet,
    joint_l1_wavelet, lsqr_sense, pcg_sense, tgv_sense_pdhg,
    homodyne, pocs_pf, pc_cd_sparse,
}
