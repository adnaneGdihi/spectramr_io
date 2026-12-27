//! `lsmr_sense`: LSMR (Fong and Saunders 2011), MINRES on the normal equations in exact arithmetic
//! from `A` and `A^H` applied separately. Its normal residual never grows, which that of LSQR does.
//!
//! Test: as LSQR, `||A^H y + mu x_ref - (A^H A + mu) x|| <= tol ||A^H y||` from the iterate.

use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::algo::stop::{Gate, Rule};
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::ops::Operator;
use crate::solvers::params::Params;
use crate::solvers::reg::l2;
use crate::solvers::space::{Op, Space, neg, num, per};
use crate::solvers::splitting::lsqr::Bidiagonal;
use crate::solvers::splitting::lsqr_sense::{From, STOP, WEIGHT, solve};

const LSMR: Algorithm = Algorithm {
    name: "lsmr",
    takes: Takes::Quadratic,
};

pub static META: SolverMeta = SolverMeta {
    name: "lsmr_sense",
    doc: "cg_sense's problem by LSMR, whose normal residual falls in every iteration, so an early \
          stop is safer than with lsqr_sense. A and A^H are applied separately.",
    citation: "Fong and Saunders, SIAM J Sci Comput 33:2950 (2011)",
    family: Family::LinearLs,
    algorithm: LSMR,
    operator: "sense_cartesian",
    regularisers: &[l2::PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none hard",
    workflows: RECONSTRUCTED,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &[],
    map_sets: Axis::Independent,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::ReferenceImage],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: nothing,
};

/// The state between two iterations; the iterate is the caller's `x`.
struct Lsmr<S: Space> {
    gate: Gate<S>,
    bi: Bidiagonal<S>,
    h: S::Vector,
    hbar: S::Vector,
    alphabar: S::Scalars,
    zetabar: S::Scalars,
    /// Of the two rotations of the last iteration.
    rho: S::Scalars,
    rhobar: S::Scalars,
    cbar: S::Scalars,
    sbar: S::Scalars,
    /// `c`, `s`, `theta`, `spare`, `step`.
    q: [S::Scalars; 5],
}

/// `r = sqrt(a^2 + b^2)`, `c = a / r`, `s = b / r`, for `a, b >= 0`; `r` is none of the others.
fn rotation<S: Space>(
    s: &S,
    (a, b): (&S::Scalars, &S::Scalars),
    (c, sn, r): (&S::Scalars, &S::Scalars, &S::Scalars),
) -> Result<()> {
    s.map(Op::Mul, per(a), per(a), c)?;
    s.map(Op::Mul, per(b), per(b), sn)?;
    s.map(Op::Add, per(c), per(sn), r)?;
    s.map(Op::Sqrt, per(r), num(0.0), r)?;
    s.map(Op::Div, per(a), per(r), c)?;
    s.map(Op::Div, per(b), per(r), sn)
}

impl<S: Space> Lsmr<S> {
    fn start(
        s: &S,
        rule: Rule,
        a: &mut impl Operator<S>,
        u0: S::Vector,
        (mu, reference2, target): From<S>,
    ) -> Result<Self> {
        let n = a.image_len();
        let zero = || s.scalars(0.0);
        let mut f = Lsmr {
            gate: Gate::new(s, rule)?,
            h: s.vector(n)?,
            hbar: s.vector(n)?,
            bi: Bidiagonal::start(s, a, u0, (mu, target))?,
            alphabar: zero()?,
            zetabar: zero()?,
            rho: s.scalars(1.0)?,
            rhobar: s.scalars(1.0)?,
            cbar: s.scalars(1.0)?,
            sbar: zero()?,
            q: [zero()?, zero()?, zero()?, zero()?, zero()?],
        };
        s.copy(&f.bi.v, &mut f.h)?;
        s.map(Op::Add, per(&f.bi.alpha), num(0.0), &f.alphabar)?;
        s.map(Op::Mul, per(&f.bi.alpha), per(&f.bi.beta), &f.zetabar)?;
        f.bi.first(s, &f.gate, reference2)?;
        Ok(f)
    }

    fn advance(
        &mut self,
        s: &S,
        n: usize,
        a: &mut impl Operator<S>,
        x: &mut S::Vector,
    ) -> Result<()> {
        for _ in 0..self.gate.left(n) {
            self.bi.next(s, a)?;
            self.rotate(s, x)?;
            if self.gate.due_next() {
                self.bi.residual(s, a, x, (&self.gate, &self.q[3]))?;
            }
            if !self.gate.round(s, |_, _| Ok(()))? {
                break;
            }
        }
        Ok(())
    }

    /// The damping rotation, the one that removes `beta`, the one of the second bidiagonal, and
    /// the step of `hbar`, `x` and `h`.
    fn rotate(&mut self, s: &S, x: &mut S::Vector) -> Result<()> {
        let [c, sn, theta, t, step] = &self.q;
        let (alpha, beta) = (&self.bi.alpha, &self.bi.beta);
        // alphahat = sqrt(alphabar^2 + mu) in `alphabar`.
        let bar = &self.alphabar;
        s.map(Op::Mul, per(bar), per(bar), bar)?;
        s.map(Op::Add, per(bar), per(&self.bi.mu), bar)?;
        s.map(Op::Sqrt, per(bar), num(0.0), bar)?;
        // 1 / (rho rhobar) of the last iteration.
        s.map(Op::Mul, per(&self.rho), per(&self.rhobar), t)?;
        s.map(Op::Div, num(1.0), per(t), step)?;
        rotation(s, (bar, beta), (c, sn, &self.rho))?;
        s.map(Op::Mul, per(sn), per(alpha), theta)?;
        s.map(Op::Mul, per(c), per(alpha), bar)?;
        // hbar = h - thetabar rho / (rho_old rhobar_old) hbar, thetabar = sbar rho.
        s.map(Op::Mul, per(step), per(&self.sbar), step)?;
        s.map(Op::Mul, per(step), per(&self.rho), step)?;
        s.map(Op::Mul, per(step), per(&self.rho), step)?;
        s.axpby(num(1.0), &self.h, neg(step), &mut self.hbar)?;
        s.map(Op::Mul, per(&self.cbar), per(&self.rho), step)?;
        rotation(s, (step, theta), (&self.cbar, &self.sbar, &self.rhobar))?;
        // x += zeta / (rho rhobar) hbar, zeta = cbar zetabar, on the active items.
        let (g, zeta) = (&self.gate, step);
        s.map(Op::Mul, per(&self.cbar), per(&self.zetabar), zeta)?;
        s.map(Op::Mul, neg(&self.sbar), per(&self.zetabar), &self.zetabar)?;
        s.map(Op::Mul, per(zeta), per(zeta), t)?;
        g.finite(s, t)?;
        s.map(Op::Mul, per(&self.rho), per(&self.rhobar), t)?;
        s.map(Op::Div, per(zeta), per(t), step)?;
        s.map(Op::Gate, per(step), per(&g.active), step)?;
        s.axpby(per(step), &self.hbar, num(1.0), x)?;
        s.map(Op::Div, per(theta), per(&self.rho), t)?;
        s.axpby(num(1.0), &self.bi.v, neg(t), &mut self.h)
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    solve(s, i, p, &mut out[0], rec, |s, rule, a, u, from, x| {
        let mut f = Lsmr::start(s, rule, a, u, from)?;
        f.advance(s, rule.max_iter, a, x)?;
        Ok(f.gate)
    })
}
