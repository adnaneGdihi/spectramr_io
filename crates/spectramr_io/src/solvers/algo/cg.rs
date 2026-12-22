//! Conjugate gradients for `N x = b`, `N` Hermitian positive (semi-)definite, one step size and
//! one direction update per item (Hestenes and Stiefel 1952).
//!
//! Test: `||r|| <= tol ||b||` with the recurrence's residual. An item that has ended takes zero
//! steps, so its `x` keeps its bits; one with `b = 0` from `x = 0` ends before its first step.
//! From `x = 0` on a singular `N` the iterates stay in its range: the minimum-norm solution.

use super::super::space::{Op, Space, neg, num, per};
use super::stop::{Gate, Rule};
use super::{Algorithm, Takes};
use crate::core::error::Result;

pub const CG: Algorithm = Algorithm {
    name: "cg",
    takes: Takes::Quadratic,
};

/// The state between two iterations.
pub struct Cg<S: Space> {
    pub gate: Gate<S>,
    r: S::Vector,
    p: S::Vector,
    q: S::Vector,
    /// `||r||^2` is `gate.size2`.
    next: S::Scalars,
    pq: S::Scalars,
    step: S::Scalars,
    back: S::Scalars,
}

impl<S: Space> Cg<S> {
    /// The start on vectors of `n` elements per item. `from_zero` declares that `x` is 0, which
    /// saves an application of `N`.
    pub fn start(
        s: &S,
        n: usize,
        rule: Rule,
        apply: &mut impl FnMut(&S, &S::Vector, &mut S::Vector) -> Result<()>,
        b: &S::Vector,
        (x, from_zero): (&S::Vector, bool),
    ) -> Result<Self> {
        let mut c = Cg {
            gate: Gate::new(s, rule)?,
            r: s.vector(n)?,
            p: s.vector(n)?,
            q: s.vector(n)?,
            next: s.scalars(0.0)?,
            pq: s.scalars(0.0)?,
            step: s.scalars(0.0)?,
            back: s.scalars(0.0)?,
        };
        s.copy(b, &mut c.r)?;
        if !from_zero {
            apply(s, x, &mut c.q)?;
            s.axpby(num(-1.0), &c.q, num(1.0), &mut c.r)?;
        }
        s.copy(&c.r, &mut c.p)?;
        s.dot(b, b, &c.gate.reference2)?;
        s.dot(&c.r, &c.r, &c.gate.size2)?;
        c.gate.test(s)?;
        Ok(c)
    }

    /// A new solve of `N x = b` from `x = 0` over the same buffers, for an outer iteration.
    pub fn restart(&mut self, s: &S, b: &S::Vector) -> Result<()> {
        self.gate.reset(s)?;
        s.copy(b, &mut self.r)?;
        s.copy(b, &mut self.p)?;
        s.dot(b, b, &self.gate.reference2)?;
        s.dot(b, b, &self.gate.size2)?;
        self.gate.test(s)
    }

    /// Up to `n` more iterations; `false` once the solve has ended.
    pub fn advance(
        &mut self,
        s: &S,
        n: usize,
        apply: &mut impl FnMut(&S, &S::Vector, &mut S::Vector) -> Result<()>,
        x: &mut S::Vector,
    ) -> Result<bool> {
        for _ in 0..self.gate.left(n) {
            let rr = &self.gate.size2;
            apply(s, &self.p, &mut self.q)?;
            s.dot(&self.p, &self.q, &self.pq)?;
            self.gate.event(s, Op::Curvature, per(&self.pq), per(rr))?;
            s.map(Op::Div, per(rr), per(&self.pq), &self.step)?;
            s.map(
                Op::Gate,
                per(&self.step),
                per(&self.gate.active),
                &self.step,
            )?;
            s.axpby(per(&self.step), &self.p, num(1.0), x)?;
            s.axpby(neg(&self.step), &self.q, num(1.0), &mut self.r)?;
            s.dot(&self.r, &self.r, &self.next)?;
            s.map(Op::Div, per(&self.next), per(rr), &self.back)?;
            s.map(Op::Add, per(&self.next), num(0.0), rr)?;
            self.gate.tick(s)?;
            if self.gate.due() {
                self.gate.test(s)?;
                if self.gate.done(s)? {
                    return Ok(false);
                }
            }
            s.axpby(num(1.0), &self.r, per(&self.back), &mut self.p)?;
        }
        Ok(self.gate.left(1) > 0)
    }
}
