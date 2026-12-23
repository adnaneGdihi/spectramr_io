//! Conjugate gradients for `N x = b`, `N` Hermitian positive (semi-)definite, one step size and
//! one direction update per item (Hestenes and Stiefel 1952).
//!
//! Test: `||r|| <= tol ||b||`. The recurrence's `r` drifts from `b - N x` in float32, so an item
//! that passes with it only claims to have converged: in the next round `N` is applied to its `x`
//! instead of its direction, and it ends if the true residual passes, else goes on from that
//! residual. The round costs no extra `N` and is not counted in the item's iterations.
//!
//! The solve's end, `max_iter` or every item ended, takes one more `N`: the reported residual is
//! that of `x`, which also settles a claim of the last round. Only a restarted solve with
//! `tol = 0`, an inner one that claims nothing, keeps the recurrence's residual instead.
//!
//! An item that has ended takes zero steps, so its `x` keeps its bits; one with `b = 0` from
//! `x = 0` ends before its first step.
//! From `x = 0` on a singular `N` the iterates stay in its range: the minimum-norm solution.

use super::super::space::{Op, Space, neg, num, per, status};
use super::stop::{Gate, Rule};
use super::{Algorithm, Takes};
use crate::core::error::Result;

pub const CG: Algorithm = Algorithm {
    name: "cg",
    takes: Takes::Quadratic,
};

/// `y = i x`, from the backend.
pub type Turn<S> = fn(&S, &<S as Space>::Vector, &mut <S as Space>::Vector) -> Result<()>;

/// The last residuals of a solve, which a new residual is made orthogonal to: float32 CG otherwise
/// loses conjugacy after about 10 iterations, and its iterate follows the rounding.
struct Basis<S: Space> {
    turn: Turn<S>,
    /// The residuals and their squared norms, 0 in a slot not filled since the last start.
    kept: Vec<(S::Vector, S::Scalars)>,
    /// `i v` of the slot in hand, and the two halves of its coefficient.
    iv: S::Vector,
    along: [S::Scalars; 2],
    pushed: usize,
}

impl<S: Space> Basis<S> {
    fn clear(&mut self, s: &S) -> Result<()> {
        self.pushed = 0;
        for (v, size2) in &mut self.kept {
            s.zero(v)?;
            s.map(Op::Add, num(0.0), num(0.0), size2)?;
        }
        Ok(())
    }

    fn push(&mut self, s: &S, r: &S::Vector, size2: &S::Scalars) -> Result<()> {
        let slot = self.pushed % self.kept.len().max(1);
        self.pushed += 1;
        let Some((v, norm2)) = self.kept.get_mut(slot) else {
            return Ok(());
        };
        s.copy(r, v)?;
        s.map(Op::Add, per(size2), num(0.0), norm2)
    }

    /// `r -= <v, r> / <v, v> v` for every kept `v`, on the items of `active`.
    fn deflate(&mut self, s: &S, active: &S::Scalars, r: &mut S::Vector) -> Result<()> {
        let filled = self.pushed.min(self.kept.len());
        for (v, norm2) in &self.kept[..filled] {
            (self.turn)(s, v, &mut self.iv)?;
            let [re, im] = &self.along;
            s.dot(v, r, re)?;
            s.dot(&self.iv, r, im)?;
            for (part, v) in [(re, v), (im, &self.iv)] {
                s.map(Op::Div, per(part), per(norm2), part)?;
                s.map(Op::Gate, per(part), per(active), part)?;
                s.axpby(neg(part), v, num(1.0), r)?;
            }
        }
        Ok(())
    }
}

/// The state between two iterations.
pub struct Cg<S: Space> {
    pub gate: Gate<S>,
    b: S::Vector,
    r: S::Vector,
    p: S::Vector,
    q: S::Vector,
    /// `||r||^2` is `gate.size2`.
    next: S::Scalars,
    pq: S::Scalars,
    step: S::Scalars,
    back: S::Scalars,
    /// 1 for the items whose residual this round computes from `x`, and 1 for the others.
    check: S::Scalars,
    run: S::Scalars,
    claims: S::Scalars,
    /// Whether the last round left claims.
    claimed: bool,
    /// Restarted: an inner solve of an outer iteration.
    inner: bool,
    /// The end of the solve has been settled.
    settled: bool,
    basis: Option<Basis<S>>,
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
            b: s.vector(n)?,
            r: s.vector(n)?,
            p: s.vector(n)?,
            q: s.vector(n)?,
            next: s.scalars(0.0)?,
            pq: s.scalars(0.0)?,
            step: s.scalars(0.0)?,
            back: s.scalars(0.0)?,
            check: s.scalars(0.0)?,
            run: s.scalars(1.0)?,
            claims: s.scalars(0.0)?,
            claimed: false,
            inner: false,
            settled: false,
            basis: None,
        };
        c.begin(s, apply, b, (x, from_zero))?;
        Ok(c)
    }

    /// Makes each new residual orthogonal to the last `keep` on vectors of `n` elements per item,
    /// from the next [`Cg::restart`] on. Setup only.
    pub fn reorthogonalise(&mut self, s: &S, n: usize, keep: usize, turn: Turn<S>) -> Result<()> {
        let slot = |_| Ok((s.vector(n)?, s.scalars(0.0)?));
        self.basis = Some(Basis {
            turn,
            kept: (0..keep).map(slot).collect::<Result<_>>()?,
            iv: s.vector(n)?,
            along: [s.scalars(0.0)?, s.scalars(0.0)?],
            pushed: 0,
        });
        Ok(())
    }

    /// A new solve of `N x = b` from `x` in the same buffers, for an outer iteration; `apply` may
    /// be another `N` of the same length.
    pub fn restart(
        &mut self,
        s: &S,
        apply: &mut impl FnMut(&S, &S::Vector, &mut S::Vector) -> Result<()>,
        b: &S::Vector,
        start: (&S::Vector, bool),
    ) -> Result<()> {
        self.gate.reset(s)?;
        s.map(Op::Add, num(0.0), num(0.0), &self.check)?;
        s.map(Op::Add, num(1.0), num(0.0), &self.run)?;
        s.map(Op::Add, num(0.0), num(0.0), &self.claims)?;
        (self.claimed, self.inner, self.settled) = (false, true, false);
        if let Some(basis) = &mut self.basis {
            basis.clear(s)?;
        }
        self.begin(s, apply, b, start)
    }

    fn begin(
        &mut self,
        s: &S,
        apply: &mut impl FnMut(&S, &S::Vector, &mut S::Vector) -> Result<()>,
        b: &S::Vector,
        (x, from_zero): (&S::Vector, bool),
    ) -> Result<()> {
        s.copy(b, &mut self.b)?;
        s.copy(b, &mut self.r)?;
        if !from_zero {
            apply(s, x, &mut self.q)?;
            s.axpby(num(-1.0), &self.q, num(1.0), &mut self.r)?;
        }
        s.copy(&self.r, &mut self.p)?;
        s.dot(b, b, &self.gate.reference2)?;
        let r = &self.r;
        self.gate.judge(s, |s, g| s.dot(r, r, &g.size2))
    }

    /// Up to `n` more rounds; `false` once the solve has ended.
    pub fn advance(
        &mut self,
        s: &S,
        n: usize,
        apply: &mut impl FnMut(&S, &S::Vector, &mut S::Vector) -> Result<()>,
        x: &mut S::Vector,
    ) -> Result<bool> {
        if self.gate.done(s)? {
            self.settle(s, apply, x)?;
            return Ok(false);
        }
        for _ in 0..self.gate.left(n) {
            let checks = std::mem::take(&mut self.claimed);
            if checks {
                s.map(Op::Add, per(&self.claims), num(0.0), &self.check)?;
                s.map(Op::IsZero, per(&self.check), num(0.0), &self.run)?;
                s.hold(&self.run, x, &mut self.p)?;
            }
            apply(s, &self.p, &mut self.q)?;
            self.step(s, checks, x)?;
            self.gate.tick(s)?;
            let due = self.gate.due();
            if due || checks {
                self.gate.claim(s, due, &self.check, &self.claims)?;
                self.claimed = due;
            }
            if checks {
                s.map(
                    Op::Sub,
                    per(&self.gate.count),
                    per(&self.check),
                    &self.gate.count,
                )?;
                s.map(Op::Add, num(0.0), num(0.0), &self.check)?;
                if self.gate.done(s)? {
                    self.settle(s, apply, x)?;
                    return Ok(false);
                }
            }
            s.axpby(num(1.0), &self.r, per(&self.back), &mut self.p)?;
        }
        let more = self.gate.left(1) > 0;
        if !more {
            self.settle(s, apply, x)?;
        }
        Ok(more)
    }

    /// The step along `p` from `q = N p`; for the items of `check`, whose `p` is `x`, instead
    /// `r = b - N x` and a restart from it.
    fn step(&mut self, s: &S, checks: bool, x: &mut S::Vector) -> Result<()> {
        let (rr, active) = (&self.gate.size2, &self.gate.active);
        s.dot(&self.p, &self.q, &self.pq)?;
        if checks {
            s.map(Op::GateOne, per(&self.pq), per(&self.run), &self.pq)?;
        }
        self.gate.event(s, Op::Broken, per(&self.pq), per(rr))?;
        s.map(Op::Div, per(rr), per(&self.pq), &self.step)?;
        s.map(Op::Gate, per(&self.step), per(active), &self.step)?;
        if checks {
            s.map(Op::Gate, per(&self.step), per(&self.run), &self.step)?;
        }
        s.axpby(per(&self.step), &self.p, num(1.0), x)?;
        if let Some(basis) = &mut self.basis {
            basis.push(s, &self.r, rr)?;
        }
        if checks {
            s.hold(&self.run, &self.b, &mut self.r)?;
            s.map(Op::Add, per(&self.step), per(&self.check), &self.step)?;
        }
        s.axpby(neg(&self.step), &self.q, num(1.0), &mut self.r)?;
        if let Some(basis) = &mut self.basis {
            basis.deflate(s, active, &mut self.r)?;
        }
        s.dot(&self.r, &self.r, &self.next)?;
        s.map(Op::Div, per(&self.next), per(rr), &self.back)?;
        if checks {
            s.map(Op::Gate, per(&self.back), per(&self.run), &self.back)?;
        }
        s.map(Op::Add, per(&self.next), num(0.0), rr)
    }

    /// Replaces the reported residual by that of `x` and ends an item that passes with it: one
    /// more `N`, once.
    fn settle(
        &mut self,
        s: &S,
        apply: &mut impl FnMut(&S, &S::Vector, &mut S::Vector) -> Result<()>,
        x: &S::Vector,
    ) -> Result<()> {
        if std::mem::replace(&mut self.settled, true) || (self.inner && self.gate.tol() == 0.0) {
            return Ok(());
        }
        self.claimed = false;
        // A converged item's residual is its true one already.
        let proven = |v: Vec<f64>| v.iter().all(|&v| v == status::CONVERGED);
        if S::HOST && s.read(&self.gate.status)?.is_some_and(proven) {
            return Ok(());
        }
        apply(s, x, &mut self.q)?;
        s.copy(&self.b, &mut self.r)?;
        s.axpby(num(-1.0), &self.q, num(1.0), &mut self.r)?;
        let r = &self.r;
        self.gate.judge(s, |s, g| s.dot(r, r, &g.size2))
    }
}
