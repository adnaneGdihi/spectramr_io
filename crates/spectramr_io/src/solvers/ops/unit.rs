//! `A / sqrt(L)` for an operator `A` with `||A||^2 <= L`. A primal-dual method weighs the operator
//! against the differences by one number; on the scaled operator that number does not depend on the
//! units of the data or on how many samples there are.

use super::Operator;
use crate::core::error::Result;
use crate::solvers::space::{Op, Space, num, per};

pub struct Unit<S: Space, A> {
    pub a: A,
    /// `1 / L`, 1 where `A` is 0, and its square root.
    pub inverse: S::Scalars,
    root: S::Scalars,
}

impl<S: Space, A: Operator<S>> Unit<S, A> {
    pub fn new(s: &S, a: A, lipschitz: &S::Scalars) -> Result<Self> {
        let (inverse, root) = (s.scalars(0.0)?, s.scalars(0.0)?);
        s.map(Op::Div, num(1.0), per(lipschitz), &inverse)?;
        s.map(Op::GateOne, per(&inverse), per(lipschitz), &inverse)?;
        s.map(Op::Sqrt, per(&inverse), num(0.0), &root)?;
        Ok(Unit { a, inverse, root })
    }
}

impl<S: Space, A: Operator<S>> Operator<S> for Unit<S, A> {
    fn image_len(&self) -> usize {
        self.a.image_len()
    }

    fn data_len(&self) -> usize {
        self.a.data_len()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.a.forward(s, x, y)?;
        s.scale(per(&self.root), y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.a.adjoint(s, y, x)?;
        s.scale(per(&self.root), x)
    }

    /// Of `y / sqrt(L)`, with `y` as measured.
    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.a.rhs(s, y, x)?;
        s.scale(per(&self.inverse), x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.a.normal(s, x, out)?;
        s.scale(per(&self.inverse), out)
    }

    /// Of `y / sqrt(L)`, with `y` as measured.
    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        self.a.misfit(s, x, y, out)?;
        s.map(Op::Mul, per(out), per(&self.inverse), out)
    }

    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        s.map(Op::Add, num(1.0), num(0.0), out)?;
        Ok(true)
    }
}
