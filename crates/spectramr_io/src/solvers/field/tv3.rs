//! The forward differences of a volume along its three axes, periodic, and the total variation
//! `lam sum sqrt(|D_z x|^2 + |D_y x|^2 + |D_x x|^2)` in index units.

use super::{Dims, voxels};
use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::reg::{Pair, Split};
use crate::solvers::space::{Norm, Op, num, per};
use crate::solvers::splitting::terms::Term;
use crate::solvers::splitting::{Along, Group, Stencil};

pub const PAIR: Pair = Pair {
    g: "l21_or_l1",
    transform: "finite_differences",
    exact_prox: false,
    quadratic: false,
};

/// `y[cy] = D_axis x[cx]` (or `+=` with `add`), or `D^H`, on blocks of one volume per item.
pub fn difference<S: Backend>(
    s: &S,
    d: Dims,
    (axis, adjoint): (usize, bool),
    add: bool,
    x: (&S::Vector, usize),
    y: (&mut S::Vector, usize),
) -> Result<()> {
    // Depth is the row axis of the volume seen as planes of `(d, h w)`.
    let (plane, along) = match axis {
        0 => ((d[0], d[1] * d[2]), Along::H),
        1 => ((d[1], d[2]), Along::H),
        _ => ((d[1], d[2]), Along::W),
    };
    let op = Stencil {
        along,
        adjoint,
        neumann: false,
    };
    s.stencil(plane, voxels(d), op, (1.0, add), x, y)
}

pub struct Tv3<S: Backend> {
    pub lam: S::Scalars,
    pub dims: Dims,
}

impl<S: Backend> Split<S> for Tv3<S> {
    fn dual_len(&self) -> usize {
        3 * voxels(self.dims)
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        (0..3).try_for_each(|a| difference(s, self.dims, (a, false), false, (x, 0), (u, a)))
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        (0..3).try_for_each(|a| difference(s, self.dims, (a, true), a > 0, (u, a), (x, 0)))
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        let plane = (self.dims[1], self.dims[2]);
        s.group(per(&self.lam), 3, Group::Clip, plane, (0, 0), u)
    }

    /// 4 per differenced axis.
    fn norm2(&self) -> f64 {
        12.0
    }
}

impl<S: Backend> Term<S> for Tv3<S> {
    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()> {
        let plane = (self.dims[1], self.dims[2]);
        s.group(num(0.0), 3, Group::Norm, plane, (0, 0), u)?;
        s.measure(Norm::One, plane, (0, 0), u, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }
}
