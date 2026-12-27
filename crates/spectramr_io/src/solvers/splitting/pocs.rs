//! POCS: the maps applied in turn, `x+ = T_m(... T_1(x))`, each a projection or a non-expansive
//! map given as a [`Prox`] whose step is unread. The limit lies in the intersection when every set
//! is closed and convex and they meet; otherwise nothing is guaranteed.
//!
//! Test: the fixed-point residual `||x+ - x|| <= tol ||x+||`. A watched solve also ends an item as
//! `diverged` when `||x+ - x||` has risen at [`RISES`] tests in a row, and gives it back the iterate
//! of its smallest change.

use super::super::algo::stop::{Gate, Rule};
use super::super::algo::{Algorithm, Takes};
use super::super::reg::Prox;
use super::super::space::{Op, Space, num, per, status};
use crate::core::error::Result;

pub const POCS: Algorithm = Algorithm {
    name: "pocs",
    takes: Takes::Maps,
};

/// The tests in a row at which the change must have risen for a watched item to end.
pub const RISES: usize = 5;

/// What a watched solve keeps: the change at the last test, the rises in a row, and the smallest
/// change with its iterate and that iterate's squared norm.
pub(in crate::solvers) struct Watch<S: Space> {
    last: S::Scalars,
    rises: S::Scalars,
    least: S::Scalars,
    reference: S::Scalars,
    best: S::Vector,
    flag: S::Scalars,
    part: S::Scalars,
}

impl<S: Space> Watch<S> {
    /// For an iterate that starts at `x`, of `n` elements per item.
    pub fn new(s: &S, n: usize, x: &S::Vector) -> Result<Self> {
        let mut w = Watch {
            last: s.scalars(f64::INFINITY)?,
            rises: s.scalars(0.0)?,
            least: s.scalars(f64::INFINITY)?,
            reference: s.scalars(0.0)?,
            best: s.vector(n)?,
            flag: s.scalars(0.0)?,
            part: s.scalars(0.0)?,
        };
        s.copy(x, &mut w.best)?;
        Ok(w)
    }

    /// Takes the change of the cycle just run, `gate.size2`, and ends the items that diverge.
    fn look(&mut self, s: &S, gate: &Gate<S>, x: &S::Vector) -> Result<()> {
        self.keep(s, gate, x)?;
        let (size, flag) = (&gate.size2, &self.flag);
        // rises = (rises + 1) when the change grew, else 0.
        s.map(Op::Gt, per(size), per(&self.last), flag)?;
        s.map(Op::Add, per(&self.rises), num(1.0), &self.rises)?;
        s.map(Op::Gate, per(&self.rises), per(flag), &self.rises)?;
        s.map(Op::Add, num(0.0), per(size), &self.last)?;
        s.map(Op::Gt, per(&self.rises), num(RISES as f64 - 0.5), flag)?;
        self.end(s, gate)
    }

    /// Ends the items whose change is larger than the reference, the size of the start.
    pub fn exceeded(&self, s: &S, gate: &Gate<S>) -> Result<()> {
        s.map(Op::Gt, per(&gate.size2), per(&gate.reference2), &self.flag)?;
        self.end(s, gate)
    }

    /// The items whose flag is set end as diverged.
    fn end(&self, s: &S, gate: &Gate<S>) -> Result<()> {
        let flag = &self.flag;
        s.map(Op::Gate, num(status::DIVERGED), per(flag), flag)?;
        gate.event(s, Op::First, per(flag), num(0.0))
    }

    /// Keeps the iterate and its reference where the change `gate.size2` is the smallest yet.
    pub fn keep(&mut self, s: &S, gate: &Gate<S>, x: &S::Vector) -> Result<()> {
        let (size, flag) = (&gate.size2, &self.flag);
        s.map(Op::Gt, per(&self.least), per(size), flag)?;
        s.map(Op::Min, per(&self.least), per(size), &self.least)?;
        s.map(Op::Gate, per(&gate.reference2), per(flag), &self.part)?;
        s.map(
            Op::First,
            per(&self.part),
            per(&self.reference),
            &self.reference,
        )?;
        s.map(Op::IsZero, per(flag), num(0.0), flag)?;
        s.hold(flag, x, &mut self.best)
    }

    /// The diverged items' iterate, change and norm become those kept.
    pub fn give_back(&mut self, s: &S, gate: &Gate<S>, x: &mut S::Vector) -> Result<()> {
        let flag = &self.flag;
        s.map(Op::Sub, per(&gate.status), num(status::DIVERGED), flag)?;
        s.map(Op::IsZero, per(flag), num(0.0), flag)?;
        s.map(Op::Gate, per(&self.least), per(flag), &self.part)?;
        s.map(Op::First, per(&self.part), per(&gate.size2), &gate.size2)?;
        s.map(Op::Gate, per(&self.reference), per(flag), &self.part)?;
        s.map(
            Op::First,
            per(&self.part),
            per(&gate.reference2),
            &gate.reference2,
        )?;
        s.map(Op::IsZero, per(flag), num(0.0), flag)?;
        s.hold(flag, &self.best, x)
    }
}

/// The state between two cycles; the iterate is `x`.
pub struct Pocs<S: Space> {
    pub gate: Gate<S>,
    pub x: S::Vector,
    old: S::Vector,
    one: S::Scalars,
    size: S::Scalars,
    part: S::Scalars,
    watch: Option<Watch<S>>,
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
            watch: None,
        };
        s.copy(x0, &mut p.x)?;
        Ok(p)
    }

    /// Ends and reports the items that diverge, for maps that are no projections.
    pub fn watched(mut self, s: &S, n: usize) -> Result<Self> {
        self.watch = Some(Watch::new(s, n, &self.x)?);
        Ok(self)
    }

    /// Up to `n` more cycles; `false` once the solve has ended.
    pub fn advance(&mut self, s: &S, n: usize, maps: &mut [&mut dyn Prox<S>]) -> Result<bool> {
        for _ in 0..self.gate.left(n) {
            s.copy(&self.x, &mut self.old)?;
            for m in maps.iter_mut() {
                m.prox(s, &self.one, &mut self.x)?;
            }
            s.dot(&self.x, &self.x, &self.size)?;
            self.gate.finite(s, &self.size)?;
            s.hold(&self.gate.active, &self.old, &mut self.x)?;
            let look = self.watch.is_some() && self.gate.measures_next();
            if look || self.gate.due_next() {
                self.residual(s)?;
            }
            let going = self.gate.round(s, |_, _| Ok(()))?;
            if look && let Some(w) = &mut self.watch {
                w.look(s, &self.gate, &self.x)?;
            }
            if !going {
                break;
            }
        }
        if let Some(w) = &mut self.watch {
            w.give_back(s, &self.gate, &mut self.x)?;
        }
        Ok(self.gate.left(1) > 0)
    }

    fn residual(&mut self, s: &S) -> Result<()> {
        let (size, part, g) = (&self.size, &self.part, &self.gate);
        s.dot_diff((&self.x, &self.old), (&self.x, &self.old), size)?;
        // An ended item keeps the size and the reference it ended with.
        g.keep(s, size, part)?;
        s.dot(&self.x, &self.x, &g.reference2)
    }
}
