//! The iteratively regularised Gauss-Newton method (Bakushinsky 1992) for `G(u) = y`: step `n`
//! solves `(J^H J + alpha_n) du = J^H (y - G(u)) - alpha_n u` by CG from 0 and then
//! `alpha_{n+1} = q alpha_n`. The number of steps is the regularisation.

use super::super::ops::NonlinOp;
use super::super::space::{Space, num};
use super::cg::{Cg, Orthogonal};
use super::stop::Rule;
use super::{Algorithm, Takes};
use crate::core::error::Result;

pub const IRGNM: Algorithm = Algorithm {
    name: "irgnm",
    takes: Takes::Nothing,
};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub steps: usize,
    pub alpha: f64,
    pub q: f64,
    /// The inner solve's stopping.
    pub rule: Rule,
}

/// The most residuals the inner solve keeps.
const KEEP: usize = 30;

/// Runs the steps on `u` from where it stands. The penalty is about 0, not the start, as in BART's
/// `nlinv`. With `orthogonal` the inner solve reorthogonalises its last `min(max_iter, 30)`
/// residuals, by complex projections.
pub fn irgnm<S: Space, G: NonlinOp<S>>(
    s: &S,
    g: &mut G,
    y: &S::Vector,
    o: Options,
    u: &mut S::Vector,
    orthogonal: Option<Orthogonal<S>>,
) -> Result<()> {
    let n = g.unknowns_len();
    // The residual of a step, then the inner solve's scratch of the data's length.
    let mut r = s.vector(g.data_len())?;
    let (mut b, mut du) = (s.vector(n)?, s.vector(n)?);
    let mut cg = Cg::start(s, n, o.rule, &mut |_, _, _| Ok(()), &b, (&du, true))?;
    if let Some(orthogonal) = orthogonal {
        cg.reorthogonalise(s, n, o.rule.max_iter.min(KEEP), orthogonal)?;
    }
    cg.unreported();
    let mut alpha = o.alpha;
    for _ in 0..o.steps {
        g.linearise_apply(s, u, &mut r)?;
        s.axpby(num(1.0), y, num(-1.0), &mut r)?;
        g.vjp(s, &r, &mut b)?;
        s.axpby(num(-alpha), u, num(1.0), &mut b)?;
        s.zero(&mut du)?;
        let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
            g.normal(s, v, out, &mut r)?;
            s.axpby(num(alpha), v, num(1.0), out)
        };
        cg.restart(s, &mut apply, &b, (&du, true))?;
        cg.advance(s, o.rule.max_iter, &mut apply, &mut du)?;
        s.axpby(num(1.0), &du, num(1.0), u)?;
        alpha *= o.q;
    }
    Ok(())
}
