//! `(A^H A + rho) x = b + rho t` by a few warm-started steps of conjugate gradients: the data step
//! of plug-and-play ADMM and of RED's fixed point.

use super::Core;
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::algo::cg::Cg;
use crate::solvers::algo::stop::Rule;
use crate::solvers::ops::Operator;
use crate::solvers::params::{Default, Must, ParamSpec};
use crate::solvers::space::{Space, num, per};

pub const CG_ITER: ParamSpec = ParamSpec {
    name: "cg_iter",
    ty: Ty::Int,
    default: Default::Int(5),
    must: Must::AtLeast(1.0),
    doc: "Warm-started CG steps of each data step.",
};

pub struct Shifted<S: Space> {
    cg: Cg<S>,
    rhs: S::Vector,
    rho: S::Scalars,
    steps: usize,
}

fn normal<S: Space>(
    s: &S,
    c: &mut Core<S>,
    rho: &S::Scalars,
    v: &S::Vector,
    out: &mut S::Vector,
) -> Result<()> {
    c.a.normal(s, v, out)?;
    s.axpby(per(rho), v, num(1.0), out)
}

impl<S: Space> Shifted<S> {
    /// The buffers, with one application of the operator.
    pub fn new(
        s: &S,
        c: &mut Core<S>,
        rho: S::Scalars,
        steps: usize,
        x0: &S::Vector,
    ) -> Result<Self> {
        let n = c.a.image_len();
        let rhs = s.vector(n)?;
        let inner = Rule {
            max_iter: steps,
            tol: 0.0,
            check_every: 1,
            early_exit: false,
        };
        let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| normal(s, c, &rho, v, out);
        let cg = Cg::start(s, n, inner, &mut apply, &rhs, (x0, false))?;
        Ok(Shifted {
            cg,
            rhs,
            rho,
            steps,
        })
    }

    pub fn rho(&self) -> &S::Scalars {
        &self.rho
    }

    /// Takes the target `t` and leaves the squared residual of the system at `x` in
    /// [`Shifted::left`].
    pub fn aim(&mut self, s: &S, c: &mut Core<S>, t: &S::Vector, x: &S::Vector) -> Result<()> {
        s.copy(&c.b, &mut self.rhs)?;
        s.axpby(per(&self.rho), t, num(1.0), &mut self.rhs)?;
        self.measure(s, c, x)
    }

    /// The true squared residual of the last system at `x` into [`Shifted::left`]: one more `A^H A`.
    pub fn measure(&mut self, s: &S, c: &mut Core<S>, x: &S::Vector) -> Result<()> {
        let rho = &self.rho;
        let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| normal(s, c, rho, v, out);
        self.cg.restart(s, &mut apply, &self.rhs, (x, false))
    }

    pub fn left(&self) -> &S::Scalars {
        &self.cg.gate.size2
    }

    /// The steps from the `x` last given to [`Shifted::aim`].
    pub fn solve(&mut self, s: &S, c: &mut Core<S>, x: &mut S::Vector) -> Result<()> {
        let rho = &self.rho;
        let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| normal(s, c, rho, v, out);
        self.cg.advance(s, self.steps, &mut apply, x)?;
        Ok(())
    }
}
