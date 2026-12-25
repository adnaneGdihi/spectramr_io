//! `minres_sense`: MINRES (Paige and Saunders 1975) on the normal equations
//! `(A^H A + mu) x = A^H y + mu x_ref`. Lanczos with Givens rotations: each iterate has the least
//! residual of its Krylov space, where that of CG has the least energy error.
//!
//! Test: `||b - N x|| <= tol ||b||`, from one more `N` at the iterate in the rounds that test.

use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::algo::stop::{Gate, Rule};
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::meta::*;
use crate::solvers::methods::cg_sense::{Apply, STOP, WEIGHT, normal_on};
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::ops::sense::Sense;
use crate::solvers::params::Params;
use crate::solvers::reg::l2;
use crate::solvers::space::{Op, Space, neg, num, per};

const MINRES: Algorithm = Algorithm {
    name: "minres",
    takes: Takes::Quadratic,
};

pub static META: SolverMeta = SolverMeta {
    name: "minres_sense",
    doc: "cg_sense's problem by MINRES: the residual of the normal equations falls in every \
          iteration. N need not be definite, so mu = 0 is no special case.",
    citation: "Paige and Saunders, SIAM J Numer Anal 12:617 (1975)",
    family: Family::LinearLs,
    algorithm: MINRES,
    operator: "sense_cartesian",
    regularisers: &[l2::PAIR],
    tier: 3,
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
    optional: &[
        Input::Weights,
        Input::ReferenceImage,
        Input::InitialImage,
        Input::Adjoint,
    ],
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

/// `sum` of two rotations' `(c, s)` and the vectors of the three-term recurrences.
struct Minres<S: Space> {
    gate: Gate<S>,
    v: S::Vector,
    v_old: S::Vector,
    q: S::Vector,
    w: S::Vector,
    w_old: S::Vector,
    beta: S::Scalars,
    /// `||r||` with its sign.
    eta: S::Scalars,
    c: S::Scalars,
    c_old: S::Scalars,
    sn: S::Scalars,
    sn_old: S::Scalars,
    /// `alpha`, `delta`, `rho1`, `rho2`, `rho3`, `spare`.
    t: [S::Scalars; 6],
}

impl<S: Space> Minres<S> {
    fn start(
        s: &S,
        (n, rule): (usize, Rule),
        apply: &mut Apply<S>,
        b: &S::Vector,
        (x, from_zero): (&S::Vector, bool),
    ) -> Result<Self> {
        let zero = || s.scalars(0.0);
        let mut f = Minres {
            gate: Gate::new(s, rule)?,
            v: s.vector(n)?,
            v_old: s.vector(n)?,
            q: s.vector(n)?,
            w: s.vector(n)?,
            w_old: s.vector(n)?,
            beta: zero()?,
            eta: zero()?,
            c: s.scalars(1.0)?,
            c_old: s.scalars(1.0)?,
            sn: zero()?,
            sn_old: zero()?,
            t: [zero()?, zero()?, zero()?, zero()?, zero()?, zero()?],
        };
        s.copy(b, &mut f.v)?;
        if !from_zero {
            apply(s, x, &mut f.q)?;
            s.axpby(num(-1.0), &f.q, num(1.0), &mut f.v)?;
        }
        s.dot(b, b, &f.gate.reference2)?;
        let (v, eta, spare) = (&mut f.v, &f.eta, &f.t[5]);
        f.gate.judge(s, |s, g| s.dot(v, v, &g.size2))?;
        s.map(Op::Sqrt, per(&f.gate.size2), num(0.0), eta)?;
        s.map(Op::Div, num(1.0), per(eta), spare)?;
        s.scale(per(spare), v)?;
        Ok(f)
    }

    fn advance(
        &mut self,
        s: &S,
        n: usize,
        apply: &mut Apply<S>,
        (b, x): (&S::Vector, &mut S::Vector),
    ) -> Result<()> {
        for _ in 0..self.gate.left(n) {
            self.lanczos(s, apply)?;
            self.rotate(s, x)?;
            if self.gate.due_next() {
                // `v_old` is free until the next Lanczos step takes `q` for it.
                apply(s, x, &mut self.v_old)?;
                s.axpby(num(1.0), b, num(-1.0), &mut self.v_old)?;
                let [_, _, size, spare, ..] = &self.t;
                s.dot(&self.v_old, &self.v_old, size)?;
                self.gate.keep(s, size, spare)?;
            }
            std::mem::swap(&mut self.v_old, &mut self.v);
            std::mem::swap(&mut self.v, &mut self.q);
            if !self.gate.round(s, |_, _| Ok(()))? {
                break;
            }
        }
        Ok(())
    }

    /// `alpha = <v, N v>`, then `q` the next Lanczos vector and `||q||` in `t[5]`.
    fn lanczos(&mut self, s: &S, apply: &mut Apply<S>) -> Result<()> {
        let [alpha, .., next] = &self.t;
        apply(s, &self.v, &mut self.q)?;
        s.axpby(neg(&self.beta), &self.v_old, num(1.0), &mut self.q)?;
        s.dot(&self.v, &self.q, alpha)?;
        s.axpby(neg(alpha), &self.v, num(1.0), &mut self.q)?;
        s.dot(&self.q, &self.q, next)?;
        s.map(Op::Sqrt, per(next), num(0.0), next)
    }

    /// The new column of the tridiagonal matrix through the last two rotations and its own, and
    /// the step along `w`. The next Lanczos vector is scaled here.
    fn rotate(&mut self, s: &S, x: &mut S::Vector) -> Result<()> {
        let [alpha, delta, rho1, rho2, rho3, next] = &self.t;
        let (c, c_old, sn, beta) = (&self.c, &self.c_old, &self.sn, &self.beta);
        // rho3 = s_old beta; with `turned` = c_old beta: rho2 = s alpha + c turned and
        // delta = c alpha - s turned.
        s.map(Op::Mul, per(&self.sn_old), per(beta), rho3)?;
        let turned = beta;
        s.map(Op::Mul, per(c_old), per(beta), turned)?;
        s.map(Op::Mul, per(c), per(turned), rho1)?;
        s.map(Op::Mul, per(sn), per(alpha), rho2)?;
        s.map(Op::Add, per(rho2), per(rho1), rho2)?;
        s.map(Op::Mul, per(sn), per(turned), rho1)?;
        s.map(Op::Mul, per(c), per(alpha), delta)?;
        s.map(Op::Sub, per(delta), per(rho1), delta)?;
        s.map(Op::Mul, per(delta), per(delta), rho1)?;
        s.map(Op::Mul, per(next), per(next), alpha)?;
        s.map(Op::Add, per(rho1), per(alpha), rho1)?;
        self.gate.finite(s, rho1)?;
        s.map(Op::Sqrt, per(rho1), num(0.0), rho1)?;
        // w = (v - rho3 w_old2 - rho2 w_old) / rho1, over the older of the two.
        std::mem::swap(&mut self.w, &mut self.w_old);
        s.axpby(neg(rho2), &self.w_old, neg(rho3), &mut self.w)?;
        s.map(Op::Div, num(1.0), per(rho1), alpha)?;
        s.axpby(num(1.0), &self.v, num(1.0), &mut self.w)?;
        s.scale(per(alpha), &mut self.w)?;
        std::mem::swap(&mut self.c, &mut self.c_old);
        std::mem::swap(&mut self.sn, &mut self.sn_old);
        s.map(Op::Div, per(delta), per(rho1), &self.c)?;
        s.map(Op::Div, per(next), per(rho1), &self.sn)?;
        s.map(Op::Mul, per(&self.c), per(&self.eta), rho2)?;
        s.map(Op::Gate, per(rho2), per(&self.gate.active), rho2)?;
        s.axpby(per(rho2), &self.w, num(1.0), x)?;
        s.map(Op::Mul, neg(&self.sn), per(&self.eta), &self.eta)?;
        s.map(Op::Div, num(1.0), per(next), rho3)?;
        s.scale(per(rho3), &mut self.q)?;
        s.map(Op::Add, per(next), num(0.0), &self.beta)
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let mut a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let data = (i.y, i.x_init, i.x_ref);
    normal_on(s, &mut a, data, p, &mut out[0], rec, |s, apply, b, at| {
        let mut f = Minres::start(s, (at.n, at.rule), apply, b, (&*at.x, at.from_zero))?;
        f.advance(s, at.rule.max_iter, apply, (b, at.x))?;
        Ok(f.gate)
    })
}
