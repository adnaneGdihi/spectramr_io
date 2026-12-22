//! `||A||^2` of an operator: its closed-form bound, or the largest eigenvalue of `A^H A` by power
//! iteration from a seeded start, the same in every item.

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

/// Power iteration approaches from below, so its estimate is raised by this before a step
/// `1 / ||A||^2` is taken from it.
const MARGIN: f64 = 1.05;
const ROUNDS: usize = 30;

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
    let n = a.image_len();
    power(s, n, (ROUNDS, seed), |s, x, y| a.normal(s, x, y), out)?;
    s.map(Op::Mul, per(out), num(MARGIN), out)?;
    Ok(Source::PowerIteration)
}

/// `out = ||N v|| / ||v||` after `rounds` of `v = N v / ||N v||`, for `apply(v, N v)` on vectors
/// of `n` elements.
pub fn power<S: Space>(
    s: &S,
    n: usize,
    (rounds, seed): (usize, u64),
    mut apply: impl FnMut(&S, &S::Vector, &mut S::Vector) -> Result<()>,
    out: &S::Scalars,
) -> Result<()> {
    let (mut v, mut av) = (s.vector(n)?, s.vector(n)?);
    let inverse = s.scalars(0.0)?;
    s.noise(seed, &mut v)?;
    for i in 0..=rounds {
        s.dot(&v, &v, out)?;
        s.map(Op::Sqrt, per(out), num(0.0), out)?;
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
