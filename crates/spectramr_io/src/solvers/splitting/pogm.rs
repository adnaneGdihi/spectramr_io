//! POGM (Taylor, Hendrickx and Glineur 2017) for `1/2 ||A x - y||^2 + R(x)`, in the form of Kim
//! and Fessler (2018, Algorithm 3 without restart and with `sigma = 1`):
//!
//! `u+ = x - step (A^H A x - b)`, `t+ = (1 + sqrt(1 + 4 t^2)) / 2`,
//! `z+ = u+ + a (u+ - u) + c (u+ - x) + e (z - x)` with `a = (t - 1) / t+`, `c = t / t+`,
//! `e = a step / zeta`; `zeta+ = step (1 + a + c)`, `x+ = prox_{zeta+ R}(z+)`.
//!
//! With `tol = 0` the last of the `max_iter` iterations takes `t+ = (1 + sqrt(1 + 8 t^2)) / 2`,
//! the factor the bound at a known horizon is proved for.
//!
//! Test: `||A^H A x+ - b + (z+ - x+) / zeta+|| <= tol ||b||`, 0 exactly at a minimiser.

use super::super::algo::stop::{Gate, Rule};
use super::super::algo::{Algorithm, Takes};
use super::super::ops::Operator;
use super::super::reg::Prox;
use super::super::space::{Coef, Op, Space, neg, num, per};
use crate::core::error::Result;

pub const POGM: Algorithm = Algorithm {
    name: "pogm",
    takes: Takes::ExactProx,
};

/// The state between two iterations; the iterate is `x`.
pub struct Pogm<S: Space> {
    pub gate: Gate<S>,
    pub x: S::Vector,
    rule: Rule,
    round: usize,
    u: S::Vector,
    next_u: S::Vector,
    z: S::Vector,
    next: S::Vector,
    grad: S::Vector,
    t: S::Scalars,
    next_t: S::Scalars,
    zeta: S::Scalars,
    a: S::Scalars,
    c: S::Scalars,
    e: S::Scalars,
    m: S::Scalars,
}

impl<S: Space> Pogm<S> {
    /// The start at `x0`, with `step <= 1 / ||A||^2` per item.
    pub fn start(
        s: &S,
        n: usize,
        rule: Rule,
        b: &S::Vector,
        step: &S::Scalars,
        x0: &S::Vector,
    ) -> Result<Self> {
        let mut f = Pogm {
            gate: Gate::new(s, rule)?,
            x: s.vector(n)?,
            u: s.vector(n)?,
            next_u: s.vector(n)?,
            z: s.vector(n)?,
            next: s.vector(n)?,
            grad: s.vector(n)?,
            t: s.scalars(1.0)?,
            next_t: s.scalars(0.0)?,
            zeta: s.scalars(0.0)?,
            a: s.scalars(0.0)?,
            c: s.scalars(0.0)?,
            e: s.scalars(0.0)?,
            m: s.scalars(0.0)?,
            rule,
            round: 0,
        };
        s.copy(x0, &mut f.x)?;
        s.copy(x0, &mut f.u)?;
        s.copy(x0, &mut f.z)?;
        s.map(Op::Add, per(step), num(0.0), &f.zeta)?;
        s.dot(b, b, &f.gate.reference2)?;
        Ok(f)
    }

    /// Up to `n` more iterations; `false` once the solve has ended.
    pub fn advance(
        &mut self,
        s: &S,
        n: usize,
        (a, r): (&mut impl Operator<S>, &mut impl Prox<S>),
        b: &S::Vector,
        step: &S::Scalars,
    ) -> Result<bool> {
        for _ in 0..self.gate.left(n) {
            self.extrapolate(s, a, b, step)?;
            s.copy(&self.next, &mut self.z)?;
            r.prox(s, &self.zeta, &mut self.next)?;
            s.dot(&self.next, &self.next, &self.m)?;
            self.gate.event(s, Op::Within, per(&self.m), num(-1.0))?;
            s.hold(&self.gate.active, &self.x, &mut self.next)?;
            self.round += 1;
            self.gate.tick(s)?;
            let due = self.gate.due();
            if due {
                self.residual(s, a, b)?;
            }
            std::mem::swap(&mut self.x, &mut self.next);
            std::mem::swap(&mut self.u, &mut self.next_u);
            if due {
                self.gate.test(s)?;
                if self.gate.done(s)? {
                    return Ok(false);
                }
            }
        }
        Ok(self.gate.left(1) > 0)
    }

    /// `next = z+`, `next_u = u+`, and the new `zeta` and `t`.
    fn extrapolate(
        &mut self,
        s: &S,
        op: &mut impl Operator<S>,
        b: &S::Vector,
        step: &S::Scalars,
    ) -> Result<()> {
        op.normal(s, &self.x, &mut self.grad)?;
        s.axpby(num(-1.0), b, num(1.0), &mut self.grad)?;
        s.copy(&self.x, &mut self.next_u)?;
        s.axpby(neg(step), &self.grad, num(1.0), &mut self.next_u)?;
        let (t, t1, a, c, e) = (&self.t, &self.next_t, &self.a, &self.c, &self.e);
        let last = self.rule.tol == 0.0 && self.round + 1 == self.rule.max_iter;
        if last {
            // (1 + sqrt(1 + 4 (sqrt 2 t)^2)) / 2
            let scaled = Coef {
                k: std::f64::consts::SQRT_2,
                s: Some(t),
            };
            s.map(Op::NextT, scaled, num(0.0), t1)?;
        } else {
            s.map(Op::NextT, per(t), num(0.0), t1)?;
        }
        s.map(Op::Momentum, per(t), per(t1), a)?;
        s.map(Op::Div, per(t), per(t1), c)?;
        s.map(Op::Div, per(step), per(&self.zeta), e)?;
        s.map(Op::Mul, per(e), per(a), e)?;
        // 1 + a + c, in `m`.
        s.map(Op::Add, num(1.0), per(a), &self.m)?;
        s.map(Op::Add, per(&self.m), per(c), &self.m)?;
        s.copy(&self.z, &mut self.next)?;
        s.axpby(per(&self.m), &self.next_u, per(e), &mut self.next)?;
        s.axpby(neg(a), &self.u, num(1.0), &mut self.next)?;
        s.map(Op::Add, per(c), per(e), c)?;
        s.axpby(neg(c), &self.x, num(1.0), &mut self.next)?;
        s.map(Op::Mul, per(step), per(&self.m), &self.zeta)?;
        s.map(Op::Add, per(t1), num(0.0), t)
    }

    /// The subgradient of the whole objective at the new iterate, of the active items, into the
    /// gate. It takes one more application of `A^H A`, on test iterations only.
    fn residual(&mut self, s: &S, op: &mut impl Operator<S>, b: &S::Vector) -> Result<()> {
        op.normal(s, &self.next, &mut self.grad)?;
        s.axpby(num(-1.0), b, num(1.0), &mut self.grad)?;
        let (m, g) = (&self.m, &self.gate);
        s.map(Op::Div, num(1.0), per(&self.zeta), m)?;
        // grad + (z+ - x+) / zeta+.
        s.axpby(per(m), &self.z, num(1.0), &mut self.grad)?;
        s.axpby(neg(m), &self.next, num(1.0), &mut self.grad)?;
        s.dot(&self.grad, &self.grad, m)?;
        // An ended item keeps the size it ended with.
        s.map(Op::Gate, per(m), per(&g.active), m)?;
        s.map(Op::Sub, num(1.0), per(&g.active), &self.e)?;
        s.map(Op::Gate, per(&g.size2), per(&self.e), &g.size2)?;
        s.map(Op::Add, per(&g.size2), per(m), &g.size2)
    }
}
