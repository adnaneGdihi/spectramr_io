//! When an item stops, and why. An item ends with a [`status`](super::super::space::status): the
//! first event it meets. From then on its iterate is held, by a mask that lives with the scalars,
//! so its result is the same alone and in a batch, and the same whether or not the loop leaves
//! early.

use super::super::space::{Coef, Op, Space, num, per};
use crate::core::error::{Error, Result};

/// The stopping options every iterative method shares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub max_iter: usize,
    /// The relative optimality residual at which an item has converged; 0 disables the test.
    pub tol: f64,
    /// Test every this many iterations and after the last, on both backends, so both stop at the same one.
    pub check_every: usize,
    /// Read the statuses on the host after each test and leave when every item has ended. On CUDA
    /// the read waits for the device; without it the loop runs `max_iter` rounds, the ended items
    /// held.
    pub early_exit: bool,
}

impl Rule {
    /// `steps` rounds without a test, inside an outer iteration.
    pub fn inner(steps: usize) -> Self {
        Rule {
            max_iter: steps,
            tol: 0.0,
            check_every: 1,
            early_exit: false,
        }
    }

    pub fn checked(self) -> Result<Self> {
        if self.check_every == 0 || !(self.tol >= 0.0 && self.tol.is_finite()) {
            return Err(Error::Value(format!(
                "a solver needs check_every >= 1 and a finite tol >= 0, got {} and {}",
                self.check_every, self.tol
            )));
        }
        Ok(self)
    }
}

pub struct Gate<S: Space> {
    rule: Rule,
    /// Iterations run so far, by every item or none.
    round: usize,
    /// 1 while the item iterates, else 0.
    pub active: S::Scalars,
    /// Iterations the item has done.
    pub count: S::Scalars,
    /// The first event of the item, 0 for none.
    pub status: S::Scalars,
    /// The squared test quantity and its squared reference at the item's last test.
    pub size2: S::Scalars,
    pub reference2: S::Scalars,
    event: S::Scalars,
}

impl<S: Space> Gate<S> {
    pub fn new(s: &S, rule: Rule) -> Result<Self> {
        Ok(Gate {
            rule: rule.checked()?,
            round: 0,
            active: s.scalars(1.0)?,
            count: s.scalars(0.0)?,
            status: s.scalars(0.0)?,
            size2: s.scalars(0.0)?,
            reference2: s.scalars(0.0)?,
            event: s.scalars(0.0)?,
        })
    }

    /// Every item iterating again from round 0, for a solve that starts over.
    pub fn reset(&mut self, s: &S) -> Result<()> {
        self.round = 0;
        s.map(Op::Add, num(1.0), num(0.0), &self.active)?;
        [&self.count, &self.status, &self.size2]
            .into_iter()
            .try_for_each(|v| s.map(Op::Add, num(0.0), num(0.0), v))
    }

    pub fn tol(&self) -> f64 {
        self.rule.tol
    }

    /// `tol^2 reference2`, what `size2` is held against.
    fn limit(&self) -> Coef<'_, S::Scalars> {
        Coef {
            k: self.rule.tol * self.rule.tol,
            s: Some(&self.reference2),
        }
    }

    /// Gives every item without a status the event just mapped, and holds the items that have one.
    fn settle(&self, s: &S) -> Result<()> {
        s.map(Op::First, per(&self.status), per(&self.event), &self.status)?;
        s.map(Op::IsZero, per(&self.status), num(0.0), &self.active)
    }

    /// Records `op(a, b)` as the event of every item that has none yet.
    pub(in crate::solvers) fn event(
        &self,
        s: &S,
        op: Op,
        a: Coef<S::Scalars>,
        b: Coef<S::Scalars>,
    ) -> Result<()> {
        s.map(op, a, b, &self.event)?;
        self.settle(s)
    }

    /// Ends the items whose `size`, a squared norm, is not finite.
    pub fn finite(&self, s: &S, size: &S::Scalars) -> Result<()> {
        self.event(s, Op::Within, per(size), num(-1.0))
    }

    /// Takes `size`, the squared test quantity of this iteration, as the active items'; one that is
    /// not finite ends its item, and an ended item keeps the size it ended with. Overwrites `size`
    /// and `spare`.
    pub fn sized(&self, s: &S, size: &S::Scalars, spare: &S::Scalars) -> Result<()> {
        self.finite(s, size)?;
        self.keep(s, size, spare)
    }

    /// `size` as the active items' `size2`, the others keep theirs. Overwrites `size` and `spare`.
    pub fn keep(&self, s: &S, size: &S::Scalars, spare: &S::Scalars) -> Result<()> {
        s.map(Op::Gate, per(size), per(&self.active), size)?;
        s.map(Op::Sub, num(1.0), per(&self.active), spare)?;
        s.map(Op::Gate, per(&self.size2), per(spare), &self.size2)?;
        s.map(Op::Add, per(&self.size2), per(size), &self.size2)
    }

    fn test(&self, s: &S) -> Result<()> {
        self.event(s, Op::Within, per(&self.size2), self.limit())
    }

    /// Ends the items whose iterate passes, `size2 <= tol^2 reference2`. `residual` puts its
    /// squared optimality residual into `size2`, taken from the iterate itself and never from a
    /// recurrence, which drifts from it: the one way to `CONVERGED` outside this module.
    pub fn judge(&self, s: &S, residual: impl FnOnce(&S, &Self) -> Result<()>) -> Result<()> {
        residual(s, self)?;
        self.test(s)
    }

    /// Ends one iteration: counts it and, when a test is due, [`Gate::judge`]s the items. `false`
    /// once the solve has ended.
    pub fn round(&mut self, s: &S, residual: impl FnOnce(&S, &Self) -> Result<()>) -> Result<bool> {
        self.tick(s)?;
        if self.due() {
            // At tol 0 the last round measures for the report and passes nothing.
            if self.rule.tol == 0.0 {
                residual(s, self)?;
            } else {
                self.judge(s, residual)?;
                if self.done(s)? {
                    return Ok(false);
                }
            }
        }
        Ok(self.left(1) > 0)
    }

    /// A test whose pass is only a claim: an item that passes while `confirmed` is 0 gets 1 in
    /// `claims` and goes on; one with `confirmed` 1 ends. Off schedule (`due` false) only the
    /// confirmed items are looked at.
    pub(super) fn claim(
        &self,
        s: &S,
        due: bool,
        confirmed: &S::Scalars,
        claims: &S::Scalars,
    ) -> Result<()> {
        s.map(Op::Within, per(&self.size2), self.limit(), &self.event)?;
        if due {
            s.map(Op::Claim, per(&self.event), per(confirmed), claims)?;
            s.map(Op::Gate, per(claims), per(&self.active), claims)?;
            // The event of an item that only claims is none yet.
            s.map(Op::Sub, per(&self.event), per(claims), &self.event)?;
        } else {
            s.map(Op::Gate, per(&self.event), per(confirmed), &self.event)?;
            s.map(Op::Add, num(0.0), num(0.0), claims)?;
        }
        self.settle(s)
    }

    /// Counts one iteration of the active items.
    pub(super) fn tick(&mut self, s: &S) -> Result<()> {
        self.round += 1;
        s.map(Op::Add, per(&self.count), per(&self.active), &self.count)
    }

    /// The rounds `n` more may run without passing `max_iter`.
    pub fn left(&self, n: usize) -> usize {
        n.min(self.rule.max_iter - self.round)
    }

    /// Whether this round ends with a test.
    pub fn due(&self) -> bool {
        self.ends_with_test(self.round)
    }

    /// Whether the round about to run is a multiple of `check_every` or the last, whatever `tol`.
    pub fn measures_next(&self) -> bool {
        self.on_schedule(self.round + 1)
    }

    /// The same of the round about to run, for what a test reads that the round overwrites.
    pub fn due_next(&self) -> bool {
        self.ends_with_test(self.round + 1)
    }

    fn ends_with_test(&self, round: usize) -> bool {
        round == self.rule.max_iter || (self.rule.tol > 0.0 && self.on_schedule(round))
    }

    fn on_schedule(&self, round: usize) -> bool {
        round == self.rule.max_iter || round.is_multiple_of(self.rule.check_every)
    }

    /// After a test: whether every item has ended, read on the host only for an early exit.
    pub fn done(&self, s: &S) -> Result<bool> {
        Ok(self.rule.early_exit
            && (s.read(&self.active)?).is_some_and(|a| a.iter().all(|&v| v == 0.0)))
    }
}
