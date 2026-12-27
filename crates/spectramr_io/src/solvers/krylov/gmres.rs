//! Restarted GMRES (Saad and Schultz 1986) for `N x = b`, any square `N`: `m` steps of Arnoldi's
//! iteration, each vector orthogonalised twice, then the least residual over their span.
//!
//! One round is a cycle of `m` steps and `m + 1` applications of `N`: the one more gives
//! `r = b - N x`, from which the next cycle starts and which the test `||r|| <= tol ||b||` reads.

use super::Ops;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::methods::cg_sense::{Apply, Start};
use crate::solvers::params::{Default, Must, ParamSpec};
use crate::solvers::space::num;

pub const GMRES: Algorithm = Algorithm {
    name: "gmres",
    takes: Takes::Quadratic,
};

pub const RESTART: &[ParamSpec] = &[ParamSpec {
    name: "restart",
    ty: Ty::Int,
    default: Default::Int(20),
    must: Must::AtLeast(1.0),
    doc: "Steps m of a cycle. One iteration is a cycle: m + 1 applications of the operator, and \
          m + 1 vectors are kept.",
}];

/// Solves from `at.x` in cycles of `m` steps.
pub fn solve<S: Ops>(
    s: &S,
    m: usize,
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
    let mut basis = s.vector(n * (m + 1))?;
    let (mut r, mut v) = (s.vector(n)?, s.vector(n)?);
    let (mut h, mut y) = (s.small(2 * (m + 1) * m)?, s.small(2 * (m + 1))?);
    let size = s.scalars(0.0)?;
    let spare = s.scalars(0.0)?;
    s.dot(b, b, &gate.reference2)?;
    s.copy(b, &mut r)?;
    if !from_zero {
        apply(s, x, &mut v)?;
        s.axpby(num(-1.0), &v, num(1.0), &mut r)?;
    }
    gate.judge(s, |s, g| s.dot(&r, &r, &g.size2))?;
    if gate.done(s)? {
        return Ok(gate);
    }
    for _ in 0..gate.left(rule.max_iter) {
        s.dot(&r, &r, &size)?;
        s.keep(&r, &size, (&mut basis, 0))?;
        s.clear(&mut h)?;
        for k in 1..=m {
            s.part((&basis, (k - 1) * n), (&mut v, 0), n)?;
            apply(s, &v, &mut r)?;
            s.orthogonalise(
                (&mut basis, k),
                m,
                &mut r,
                (&mut h, &mut y),
                (&gate.active, &spare),
            )?;
        }
        s.least_squares(m, (&size, &gate.active), &mut h, &mut y)?;
        s.accumulate((&basis, m), &y, &gate.active, x)?;
        apply(s, x, &mut r)?;
        s.axpby(num(1.0), b, num(-1.0), &mut r)?;
        s.dot(&r, &r, &size)?;
        gate.sized(s, &size, &spare)?;
        if !gate.round(s, |_, _| Ok(()))? {
            break;
        }
    }
    Ok(gate)
}
