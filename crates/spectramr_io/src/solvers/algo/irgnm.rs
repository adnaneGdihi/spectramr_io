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

/// The vectors of a run of the method, taken once; [`Irgnm::run`] may be called again.
pub struct Irgnm<S: Space> {
    r: S::Vector,
    jd: S::Vector,
    b: S::Vector,
    du: S::Vector,
    cg: Cg<S>,
}

impl<S: Space> Irgnm<S> {
    /// The inner solve reorthogonalises its last `min(max_iter, 30)` residuals.
    pub fn new<G: NonlinOp<S>>(
        s: &S,
        g: &G,
        rule: Rule,
        orthogonal: Orthogonal<S>,
    ) -> Result<Self> {
        let n = g.unknowns_len();
        let (r, jd) = (s.vector(g.data_len())?, s.vector(g.data_len())?);
        let (b, du) = (s.vector(n)?, s.vector(n)?);
        let mut cg = Cg::start(s, n, rule, &mut |_, _, _| Ok(()), &b, (&du, true))?;
        cg.reorthogonalise(s, n, rule.max_iter.min(KEEP), orthogonal)?;
        cg.unreported();
        Ok(Irgnm { r, jd, b, du, cg })
    }

    /// Runs the steps of `o` on `u` from where it stands. The penalty is about `reference`, or 0
    /// without one, as in BART's `nlinv`. `after` sees `u` after every step.
    #[allow(clippy::too_many_arguments)]
    pub fn run<G: NonlinOp<S>>(
        &mut self,
        s: &S,
        g: &mut G,
        y: &S::Vector,
        o: Options,
        u: &mut S::Vector,
        reference: Option<&S::Vector>,
        after: &mut dyn FnMut(&S, &mut S::Vector) -> Result<()>,
    ) -> Result<()> {
        let Irgnm { r, jd, b, du, cg } = self;
        let mut alpha = o.alpha;
        for _ in 0..o.steps {
            g.linearise_apply(s, u, r)?;
            s.axpby(num(1.0), y, num(-1.0), r)?;
            g.vjp(s, r, b)?;
            s.axpby(num(-alpha), u, num(1.0), b)?;
            if let Some(about) = reference {
                s.axpby(num(alpha), about, num(1.0), b)?;
            }
            s.zero(du)?;
            let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
                g.jvp(s, v, jd)?;
                g.vjp(s, jd, out)?;
                s.axpby(num(alpha), v, num(1.0), out)
            };
            cg.restart(s, &mut apply, b, (du, true))?;
            cg.advance(s, o.rule.max_iter, &mut apply, du)?;
            s.axpby(num(1.0), du, num(1.0), u)?;
            after(s, u)?;
            alpha *= o.q;
        }
        Ok(())
    }
}
