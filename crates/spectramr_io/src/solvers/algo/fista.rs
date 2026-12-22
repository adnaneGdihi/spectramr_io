//! FISTA (Beck and Teboulle 2009) for `1/2 ||A x - y||^2 + R(x)`, from `b = A^H y`:
//!
//! `x+ = prox_{step R}(z - step (A^H A z - b))`, `t+ = (1 + sqrt(1 + 4 t^2)) / 2`,
//! `z = x+ + (t - 1) / t+ (x+ - x)`; ISTA is `momentum = false`, `z = x+`.
//!
//! With `restart` an item whose momentum points uphill, `Re <z - x+, x+ - x> > 0`, starts its `t`
//! over (O'Donoghue and Candes 2015, the gradient scheme).
//!
//! Test: the gradient mapping `||z - x+|| / step <= tol ||b||`, which is 0 exactly at a minimiser.
//! It is taken as no smaller than float32 resolves it, `2^-24 ||x+|| / step`: a step so short that
//! `x+` rounds to `z` proves nothing.

use super::super::ops::Operator;
use super::super::reg::Prox;
use super::super::space::{Op, Space, neg, num, per};
use super::stop::{Gate, Rule};
use super::{Algorithm, Takes};
use crate::core::error::Result;

pub const FISTA: Algorithm = Algorithm {
    name: "fista",
    takes: Takes::ExactProx,
};

/// The rounding unit of float32.
const UNIT: f64 = 1.0 / (1u32 << 24) as f64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub rule: Rule,
    pub momentum: bool,
    pub restart: bool,
}

/// The state between two iterations; the iterate is `x`.
pub struct Fista<S: Space> {
    pub gate: Gate<S>,
    pub x: S::Vector,
    o: Options,
    z: S::Vector,
    /// Between the two halves of an iteration, the point the prox is taken of and then its value.
    pub v: S::Vector,
    /// `1 / step`.
    lip: S::Scalars,
    t: S::Scalars,
    next: S::Scalars,
    m: S::Scalars,
}

impl<S: Space> Fista<S> {
    /// The start at `x0`, with `step <= 1 / ||A||^2` per item.
    pub fn start(
        s: &S,
        n: usize,
        o: Options,
        b: &S::Vector,
        step: &S::Scalars,
        x0: &S::Vector,
    ) -> Result<Self> {
        let mut f = Fista {
            gate: Gate::new(s, o.rule)?,
            x: s.vector(n)?,
            z: s.vector(n)?,
            v: s.vector(n)?,
            lip: s.scalars(0.0)?,
            t: s.scalars(1.0)?,
            next: s.scalars(0.0)?,
            m: s.scalars(0.0)?,
            o,
        };
        s.copy(x0, &mut f.x)?;
        s.copy(x0, &mut f.z)?;
        s.map(Op::Div, num(1.0), per(step), &f.lip)?;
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
            self.gradient(s, a, b, step)?;
            r.prox(s, step, &mut self.v)?;
            if !self.accept(s)? {
                return Ok(false);
            }
        }
        Ok(self.gate.left(1) > 0)
    }

    /// The first half of an iteration: `v = z - step (A^H A z - b)`. The caller then replaces `v`
    /// by its prox, or by a denoiser's output, and calls [`Fista::accept`].
    pub fn gradient(
        &mut self,
        s: &S,
        a: &mut impl Operator<S>,
        b: &S::Vector,
        step: &S::Scalars,
    ) -> Result<()> {
        a.normal(s, &self.z, &mut self.v)?;
        s.axpby(num(-1.0), b, num(1.0), &mut self.v)?;
        s.axpby(num(1.0), &self.z, neg(step), &mut self.v)
    }

    /// The second half: takes `v` as the new iterate; `false` once the solve has ended.
    pub fn accept(&mut self, s: &S) -> Result<bool> {
        self.measure(s)?;
        s.hold(&self.gate.active, &self.x, &mut self.v)?;
        self.gate.tick(s)?;
        self.momentum(s)?;
        s.extrapolate(&self.v, &self.x, per(&self.m), &mut self.z)?;
        std::mem::swap(&mut self.v, &mut self.x);
        if self.gate.due() {
            self.resolve(s)?;
            self.gate.test(s)?;
            if self.gate.done(s)? {
                return Ok(false);
            }
        }
        Ok(self.gate.left(1) > 0)
    }

    /// The gradient mapping's squared norm of the active items; a non-finite one ends its item
    /// before the iterate is taken.
    fn measure(&self, s: &S) -> Result<()> {
        let (g, m) = (&self.gate, &self.m);
        s.dot_diff((&self.z, &self.v), (&self.z, &self.v), m)?;
        s.map(Op::Mul, per(m), per(&self.lip), m)?;
        s.map(Op::Mul, per(m), per(&self.lip), m)?;
        g.event(s, Op::Within, per(m), num(-1.0))?;
        // An ended item keeps the size it ended with.
        s.map(Op::Gate, per(m), per(&g.active), m)?;
        s.map(Op::Sub, num(1.0), per(&g.active), &self.next)?;
        s.map(Op::Gate, per(&g.size2), per(&self.next), &g.size2)?;
        s.map(Op::Add, per(&g.size2), per(m), &g.size2)
    }

    /// Raises the active items' test quantity to what float32 resolves at `x`.
    fn resolve(&self, s: &S) -> Result<()> {
        let (g, m) = (&self.gate, &self.m);
        s.dot(&self.x, &self.x, m)?;
        s.map(Op::Mul, per(m), per(&self.lip), m)?;
        s.map(Op::Mul, per(m), per(&self.lip), m)?;
        s.map(Op::Mul, per(m), num(UNIT * UNIT), m)?;
        s.map(Op::Gate, per(m), per(&g.active), m)?;
        s.map(Op::Max, per(&g.size2), per(m), &g.size2)
    }

    /// `m` = the weight of the next extrapolation.
    fn momentum(&self, s: &S) -> Result<()> {
        let (t, next, m) = (&self.t, &self.next, &self.m);
        if !self.o.momentum {
            return s.map(Op::Add, num(0.0), num(0.0), m);
        }
        if self.o.restart {
            s.dot_diff((&self.z, &self.v), (&self.v, &self.x), m)?;
            s.map(Op::Gt, per(m), num(0.0), m)?;
            s.map(Op::IsZero, per(m), num(0.0), m)?;
            s.map(Op::GateOne, per(t), per(m), t)?;
        }
        s.map(Op::NextT, per(t), num(0.0), next)?;
        s.map(Op::Momentum, per(t), per(next), m)?;
        s.map(Op::Add, per(next), num(0.0), t)
    }
}
