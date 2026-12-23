//! `R(x) = lam / 2 ||x||^2`: Tikhonov. `cg` takes its weight as a shift of the normal operator;
//! the prox is the shrinkage `x / (1 + step lam)`.

use super::super::space::{Coef, Op, Space, num, per};
use super::{Pair, Prox};
use crate::core::error::Result;

pub const PAIR: Pair = Pair {
    g: "squared_l2",
    transform: "identity",
    exact_prox: true,
    quadratic: true,
};

pub struct L2<S: Space> {
    lam: S::Scalars,
    t: S::Scalars,
}

impl<S: Space> L2<S> {
    pub fn new(s: &S, lam: S::Scalars) -> Result<Self> {
        Ok(L2 {
            t: s.scalars(0.0)?,
            lam,
        })
    }

    /// `out += lam x`, the gradient added to a normal operator's result.
    pub fn add_gradient(&self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        s.axpby(per(&self.lam), x, num(1.0), out)
    }
}

impl<S: Space> Prox<S> for L2<S> {
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.dot(x, x, out)?;
        let half = Coef {
            k: 0.5,
            s: Some(&self.lam),
        };
        s.map(Op::Mul, per(out), half, out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        s.map(Op::Mul, per(step), per(&self.lam), &self.t)?;
        s.map(Op::Add, num(1.0), per(&self.t), &self.t)?;
        s.map(Op::Div, num(1.0), per(&self.t), &self.t)?;
        s.scale(per(&self.t), x)
    }
}
