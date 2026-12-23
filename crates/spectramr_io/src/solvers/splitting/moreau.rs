//! `R(x)` with a proximal map as a term of a primal-dual method: `K = I`, and by Moreau's identity
//! `prox_{sigma R*}(u) = u - sigma prox_{R / sigma}(u / sigma)`.

use super::super::reg::{Prox, Split};
use super::super::space::{Op, Space, neg, num, per};
use super::terms::Term;
use crate::core::error::Result;
use crate::solvers::Backend;

pub struct Moreau<S: Space, R> {
    r: R,
    n: usize,
    inverse: S::Scalars,
    v: S::Vector,
}

impl<S: Space, R: Prox<S>> Moreau<S, R> {
    /// On vectors of `n` elements.
    pub fn new(s: &S, r: R, n: usize) -> Result<Self> {
        Ok(Moreau {
            r,
            n,
            inverse: s.scalars(0.0)?,
            v: s.vector(n)?,
        })
    }
}

impl<S: Space, R: Prox<S>> Split<S> for Moreau<S, R> {
    fn dual_len(&self) -> usize {
        self.n
    }

    fn analyse(&mut self, s: &S, x: &S::Vector, u: &mut S::Vector) -> Result<()> {
        s.copy(x, u)
    }

    fn synthesise(&mut self, s: &S, u: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.copy(u, x)
    }

    fn dual_prox(&mut self, s: &S, sigma: &S::Scalars, u: &mut S::Vector) -> Result<()> {
        s.map(Op::Div, num(1.0), per(sigma), &self.inverse)?;
        s.copy(u, &mut self.v)?;
        s.scale(per(&self.inverse), &mut self.v)?;
        self.r.prox(s, &self.inverse, &mut self.v)?;
        s.axpby(neg(sigma), &self.v, num(1.0), u)
    }

    fn norm2(&self) -> f64 {
        1.0
    }
}

impl<S: Backend, R: Prox<S>> Term<S> for Moreau<S, R> {
    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()> {
        self.r.value(s, u, out)
    }
}
