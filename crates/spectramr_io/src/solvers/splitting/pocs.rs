//! POCS: the maps applied in turn, `x+ = T_m(... T_1(x))`, each a projection or a non-expansive
//! map given as a [`Prox`] whose step is unread. The limit lies in the intersection when every set
//! is closed and convex and they meet; otherwise nothing is guaranteed.
//!
//! Test: the fixed-point residual `||x+ - x|| <= tol ||x+||`.

use super::super::algo::stop::{Gate, Rule};
use super::super::algo::{Algorithm, Takes};
use super::super::reg::Prox;
use super::super::space::{Op, Space, num, per};
use crate::core::error::Result;

pub const POCS: Algorithm = Algorithm {
    name: "pocs",
    takes: Takes::Maps,
};

/// The state between two cycles; the iterate is `x`.
pub struct Pocs<S: Space> {
    pub gate: Gate<S>,
    pub x: S::Vector,
    old: S::Vector,
    one: S::Scalars,
    size: S::Scalars,
    part: S::Scalars,
}

impl<S: Space> Pocs<S> {
    /// The start at `x0`, on vectors of `n` elements per item.
    pub fn start(s: &S, n: usize, rule: Rule, x0: &S::Vector) -> Result<Self> {
        let mut p = Pocs {
            gate: Gate::new(s, rule)?,
            x: s.vector(n)?,
            old: s.vector(n)?,
            one: s.scalars(1.0)?,
            size: s.scalars(0.0)?,
            part: s.scalars(0.0)?,
        };
        s.copy(x0, &mut p.x)?;
        Ok(p)
    }

    /// Up to `n` more cycles; `false` once the solve has ended.
    pub fn advance(&mut self, s: &S, n: usize, maps: &mut [&mut dyn Prox<S>]) -> Result<bool> {
        for _ in 0..self.gate.left(n) {
            s.copy(&self.x, &mut self.old)?;
            for m in maps.iter_mut() {
                m.prox(s, &self.one, &mut self.x)?;
            }
            s.dot(&self.x, &self.x, &self.size)?;
            self.gate.event(s, Op::Within, per(&self.size), num(-1.0))?;
            s.hold(&self.gate.active, &self.old, &mut self.x)?;
            self.gate.tick(s)?;
            if self.gate.due() {
                self.residual(s)?;
                self.gate.test(s)?;
                if self.gate.done(s)? {
                    return Ok(false);
                }
            }
        }
        Ok(self.gate.left(1) > 0)
    }

    fn residual(&mut self, s: &S) -> Result<()> {
        let (size, part, g) = (&self.size, &self.part, &self.gate);
        s.dot_diff((&self.x, &self.old), (&self.x, &self.old), size)?;
        // An ended item keeps the size and the reference it ended with.
        s.map(Op::Gate, per(size), per(&g.active), size)?;
        s.map(Op::Sub, num(1.0), per(&g.active), part)?;
        s.map(Op::Gate, per(&g.size2), per(part), &g.size2)?;
        s.map(Op::Add, per(&g.size2), per(size), &g.size2)?;
        s.dot(&self.x, &self.x, &g.reference2)
    }
}
