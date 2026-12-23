//! The iteratively regularised Gauss-Newton method (Bakushinsky 1992) for `G(u) = y`: step `n`
//! solves `(J^H J + alpha_n) du = J^H (y - G(u)) - alpha_n u` by CG from 0 and then
//! `alpha_{n+1} = q alpha_n`. The number of steps is the regularisation.

use super::super::ops::NonlinOp;
use super::super::space::{Op, Space, num, per};
use super::cg::Cg;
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

/// Runs the steps on `u` from where it stands, `inner` taking each item's longest inner solve. The
/// penalty is about 0, not the start, as in BART's `nlinv`.
pub fn irgnm<S: Space, G: NonlinOp<S>>(
    s: &S,
    g: &mut G,
    y: &S::Vector,
    o: Options,
    u: &mut S::Vector,
    inner: &S::Scalars,
) -> Result<()> {
    let n = g.unknowns_len();
    let (mut r, mut jd) = (s.vector(g.data_len())?, s.vector(g.data_len())?);
    let (mut b, mut du) = (s.vector(n)?, s.vector(n)?);
    let mut cg = Cg::start(s, n, o.rule, &mut |_, _, _| Ok(()), &b, (&du, true))?;
    let mut alpha = o.alpha;
    s.map(Op::Add, num(0.0), num(0.0), inner)?;
    for _ in 0..o.steps {
        g.linearise(s, u)?;
        g.apply(s, u, &mut r)?;
        s.axpby(num(1.0), y, num(-1.0), &mut r)?;
        g.vjp(s, &r, &mut b)?;
        s.axpby(num(-alpha), u, num(1.0), &mut b)?;
        s.zero(&mut du)?;
        let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
            g.jvp(s, v, &mut jd)?;
            g.vjp(s, &jd, out)?;
            s.axpby(num(alpha), v, num(1.0), out)
        };
        cg.restart(s, &mut apply, &b, (&du, true))?;
        cg.advance(s, o.rule.max_iter, &mut apply, &mut du)?;
        s.map(Op::Max, per(inner), per(&cg.gate.count), inner)?;
        s.axpby(num(1.0), &du, num(1.0), u)?;
        alpha *= o.q;
    }
    Ok(())
}
