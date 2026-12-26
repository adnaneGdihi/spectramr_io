//! BiCGSTAB (van der Vorst 1992) for `N x = b`, any square `N`: two applications of `N` an
//! iteration and seven vectors, where GMRES keeps its whole cycle.
//!
//! The recurrence's `r` drifts from `b - N x` in float32. A round that tests takes the true
//! residual, one more `N`; an item whose recurrence passes while the true residual does not starts
//! again from the latter.

use super::{Ops, Ratio};
use crate::core::error::Result;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::methods::cg_sense::{Apply, Start};
use crate::solvers::space::{Coef, Op, num, per};

pub const BICGSTAB: Algorithm = Algorithm {
    name: "bicgstab",
    takes: Takes::Quadratic,
};

/// Solves from `at.x`.
pub fn solve<S: Ops>(
    s: &S,
    apply: &mut Apply<S>,
    b: &S::Vector,
    at: Start<S::Vector>,
) -> Result<Gate<S>> {
    let Start {
        n,
        rule,
        x,
        from_zero,
    } = at;
    let mut gate = Gate::new(s, rule)?;
    let (mut r, mut p, mut v, mut t) = (s.vector(n)?, s.vector(n)?, s.vector(n)?, s.vector(n)?);
    let (mut shadow, mut fresh) = (s.vector(n)?, s.vector(n)?);
    let new = || s.small(2);
    let (mut rho, mut old, mut alpha, mut omega) = (new()?, new()?, new()?, new()?);
    let (mut beta, mut part) = (new()?, new()?);
    let (size, spare) = (s.scalars(0.0)?, s.scalars(0.0)?);
    // 0 where the next direction is the residual itself.
    let on = s.scalars(0.0)?;
    s.dot(b, b, &gate.reference2)?;
    s.copy(b, &mut r)?;
    if !from_zero {
        apply(s, x, &mut t)?;
        s.axpby(num(-1.0), &t, num(1.0), &mut r)?;
    }
    s.copy(&r, &mut shadow)?;
    gate.judge(s, |s, g| s.dot(&r, &r, &g.size2))?;
    if gate.done(s)? {
        return Ok(gate);
    }
    for _ in 0..gate.left(rule.max_iter) {
        // beta = (rho / rho_old) (alpha / omega), p = r + beta (p - omega v).
        s.cdot(&shadow, &r, &mut rho)?;
        s.ratio(Ratio::Div, (&rho, &old), &on, &mut beta)?;
        s.ratio(Ratio::Div, (&alpha, &omega), &on, &mut part)?;
        std::mem::swap(&mut old, &mut rho);
        s.ratio(Ratio::Mul, (&beta, &part), &on, &mut rho)?;
        s.add_times((-1.0, &omega), &v, &mut p)?;
        s.follow(&rho, &r, &mut p)?;
        apply(s, &p, &mut v)?;
        s.cdot(&shadow, &v, &mut part)?;
        s.ratio(Ratio::Div, (&old, &part), &gate.active, &mut alpha)?;
        s.add_times((-1.0, &alpha), &v, &mut r)?;
        apply(s, &r, &mut t)?;
        s.cdot(&t, &r, &mut beta)?;
        s.cdot(&t, &t, &mut part)?;
        s.ratio(Ratio::Div, (&beta, &part), &gate.active, &mut omega)?;
        s.add_times((1.0, &alpha), &p, x)?;
        s.add_times((1.0, &omega), &r, x)?;
        s.add_times((-1.0, &omega), &t, &mut r)?;
        s.map(Op::Add, num(1.0), num(0.0), &on)?;
        if gate.due_next() {
            apply(s, x, &mut fresh)?;
            s.axpby(num(1.0), b, num(-1.0), &mut fresh)?;
            // on = 1 while the recurrence's residual is above the limit.
            let limit = Coef {
                k: rule.tol * rule.tol,
                s: Some(&gate.reference2),
            };
            s.dot(&r, &r, &size)?;
            s.map(Op::Gt, per(&size), limit, &on)?;
            s.dot(&fresh, &fresh, &size)?;
            gate.sized(s, &size, &spare)?;
            s.hold(&on, &fresh, &mut r)?;
            s.hold(&on, &fresh, &mut shadow)?;
        }
        if !gate.round(s, |_, _| Ok(()))? {
            break;
        }
    }
    Ok(gate)
}
