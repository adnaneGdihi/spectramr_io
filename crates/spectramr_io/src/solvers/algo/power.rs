//! `||A||^2` of an operator: its closed-form bound, or one of the largest eigenvalue of `A^H A` by
//! power iteration from a seeded start, the same in every item.
//!
//! The iterates' own norm is no bound: from below it can stay near a cluster of eigenvalues that
//! hides a larger one. But `||N^k v|| >= L^k |<v, e>|` with `e` the eigenvector of `L`, and a
//! Gaussian `v` of `n` elements has `|<v, e>|^2 < d^2 ||v||^2 / n` with probability `d^2` only
//! (Kuczynski and Wozniakowski 1992), so `(||N^k v|| / ||v|| sqrt(n) / d)^(1/k)` bounds `L`.

use super::super::ops::Operator;
use super::super::space::{Op, Space, num, per};
use crate::core::error::Result;

/// How a [`norm2`] was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Bound = 0,
    PowerIteration = 1,
    Given = 2,
}

/// `k`, the root of [`Op::Root32`].
const ROUNDS: usize = 32;
/// `d`: the bound fails for one start in 10^4.
const MISS: f64 = 0.01;

/// A value `>= ||A||^2` per item into `out`, for `seed` when it has to be estimated.
pub fn norm2<S: Space>(
    s: &S,
    a: &mut impl Operator<S>,
    seed: u64,
    out: &S::Scalars,
) -> Result<Source> {
    if a.bound(s, out)? {
        return Ok(Source::Bound);
    }
    estimate(s, a, seed, out)?;
    Ok(Source::PowerIteration)
}

/// [`norm2`] by the power iteration even where the operator knows a bound.
pub fn estimate<S: Space>(
    s: &S,
    a: &mut impl Operator<S>,
    seed: u64,
    out: &S::Scalars,
) -> Result<()> {
    let n = a.image_len();
    let growth = s.scalars(((n as f64).sqrt() / MISS).powf(1.0 / ROUNDS as f64))?;
    let apply = |s: &S, x: &S::Vector, y: &mut S::Vector| a.normal(s, x, y);
    iterate(s, n, (ROUNDS, seed), apply, (out, Some(&growth)))?;
    s.map(Op::Add, per(&growth), num(0.0), out)
}

/// `out = ||N v|| / ||v||` after `rounds` of `v = N v / ||N v||`, for `apply(v, N v)` on vectors
/// of `n` elements.
pub fn power<S: Space>(
    s: &S,
    n: usize,
    rule: (usize, u64),
    apply: impl FnMut(&S, &S::Vector, &mut S::Vector) -> Result<()>,
    out: &S::Scalars,
) -> Result<()> {
    iterate(s, n, rule, apply, (out, None))
}

/// [`power`], with `growth` multiplied by the 32nd root of `||N v||` in every round.
fn iterate<S: Space>(
    s: &S,
    n: usize,
    (rounds, seed): (usize, u64),
    mut apply: impl FnMut(&S, &S::Vector, &mut S::Vector) -> Result<()>,
    (out, growth): (&S::Scalars, Option<&S::Scalars>),
) -> Result<()> {
    let (mut v, mut av) = (s.vector(n)?, s.vector(n)?);
    let inverse = s.scalars(0.0)?;
    s.noise(seed, &mut v)?;
    for i in 0..=rounds {
        s.dot(&v, &v, out)?;
        s.map(Op::Sqrt, per(out), num(0.0), out)?;
        if let Some(g) = growth.filter(|_| i > 0) {
            s.map(Op::Root32, per(g), per(out), g)?;
        }
        if i == rounds {
            break;
        }
        s.map(Op::Div, num(1.0), per(out), &inverse)?;
        s.scale(per(&inverse), &mut v)?;
        apply(s, &v, &mut av)?;
        std::mem::swap(&mut v, &mut av);
    }
    Ok(())
}
