//! `R(x) = lam ||x||_1` on the image: the complex soft threshold.

use super::super::space::{Norm, Op, Space, per};
use super::{Pair, Prox, Split};
use crate::core::error::Result;

pub const PAIR: Pair = Pair {
    g: "l1",
    transform: "identity",
    exact_prox: true,
    quadratic: false,
};

pub struct L1<S: Space> {
    lam: S::Scalars,
    t: S::Scalars,
    plane: (usize, usize),
    n: usize,
}

impl<S: Space> L1<S> {
    /// On image vectors of `n` elements in `(h, w)` planes.
    pub fn new(s: &S, lam: S::Scalars, plane: (usize, usize), n: usize) -> Result<Self> {
        Ok(L1 {
            t: s.scalars(0.0)?,
            lam,
            plane,
            n,
        })
    }
}

impl<S: Space> Prox<S> for L1<S> {
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.measure(Norm::One, self.plane, (0, 0), x, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        s.map(Op::Mul, per(step), per(&self.lam), &self.t)?;
        s.soft(per(&self.t), self.plane, (0, 0), x)
    }
}

impl<S: Space> Split<S> for L1<S> {
    fn dual_len(&self) -> usize {
        self.n
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        s.copy(x, u)
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.copy(u, x)
    }

    fn dual_prox(&mut self, s: &S, _: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        s.clip(per(&self.lam), self.plane, (0, 0), u)
    }

    fn norm2(&self) -> f64 {
        1.0
    }
}
