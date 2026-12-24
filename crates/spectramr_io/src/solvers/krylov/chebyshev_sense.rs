//! `chebyshev_sense`: Chebyshev semi-iteration (Golub and Varga 1961; Saad, algorithm 12.1) on
//! `(A^H A + mu) x = A^H y + mu x_ref`, whose eigenvalues lie in `[mu, L + mu]`: with
//! `t = L/2 + mu`, `d = L/2` and `rho_0 = d / t`,
//!
//! `x += p`, `r -= N p`, `rho' = 1 / (2 t / d - rho)`, `p = rho' rho p + (2 rho' / d) r`.
//!
//! The steps are known before the data: no inner product, and the result is the same linear
//! function of the data in every call. The bound `L` must hold, or the iteration grows.
//!
//! Test: `||r|| <= tol ||b||` with `r = b - N x` taken anew in the rounds that test.

use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::algo::power::estimate;
use crate::solvers::algo::stop::{Gate, Rule};
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::meta::*;
use crate::solvers::methods::cg_sense::{Apply, Start, normal_on};
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE, stop};
use crate::solvers::reg::l2;
use crate::solvers::space::{Coef, Op, Space, num, per};

const CHEBYSHEV: Algorithm = Algorithm {
    name: "chebyshev",
    takes: Takes::Quadratic,
};
const STOP: &[ParamSpec] = &stop(100, 1e-5, 1e-7);
const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "mu",
        ty: Ty::Number,
        default: Default::Number(0.01),
        must: Must::Above(0.0),
        doc: "The weight of mu/2 ||x - x_ref||^2, relative to the bound L of ||A||^2, and the \
              lower end of the interval: the error falls by about 1 - 2 sqrt(mu / L) an iteration.",
    },
    SCALE,
    ParamSpec {
        name: "bound",
        ty: Ty::Text,
        default: Default::Text("operator"),
        must: Must::OneOf(&["operator", "power"]),
        doc: "Where L comes from: the operator's closed form, or a seeded power iteration of 32 \
              applications, which fails to bound for one start in 10^4.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "chebyshev_sense",
    doc: "cg_sense's problem by Chebyshev semi-iteration: fixed steps from the eigenvalue interval \
          [mu, L + mu], no inner product. cg_sense needs fewer iterations.",
    citation: "Golub and Varga, Numer Math 3:147 (1961); Saad, Iterative Methods for Sparse Linear \
               Systems, 2nd ed., alg 12.1 (2003)",
    family: Family::LinearLs,
    algorithm: CHEBYSHEV,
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

struct Chebyshev<S: Space> {
    gate: Gate<S>,
    r: S::Vector,
    p: S::Vector,
    q: S::Vector,
    /// `2 / d` and `2 t / d`.
    two_over: S::Scalars,
    ratio: S::Scalars,
    rho: S::Scalars,
    next: S::Scalars,
    spare: S::Scalars,
}

impl<S: Space> Chebyshev<S> {
    /// For eigenvalues in `[mu, lipschitz + mu]`.
    fn start(
        s: &S,
        (n, rule): (usize, Rule),
        apply: &mut Apply<S>,
        (b, lipschitz, mu): (&S::Vector, &S::Scalars, &S::Scalars),
        (x, from_zero): (&S::Vector, bool),
    ) -> Result<Self> {
        let mut f = Chebyshev {
            gate: Gate::new(s, rule)?,
            r: s.vector(n)?,
            p: s.vector(n)?,
            q: s.vector(n)?,
            two_over: s.scalars(0.0)?,
            ratio: s.scalars(0.0)?,
            rho: s.scalars(0.0)?,
            next: s.scalars(0.0)?,
            spare: s.scalars(0.0)?,
        };
        s.copy(b, &mut f.r)?;
        if !from_zero {
            apply(s, x, &mut f.q)?;
            s.axpby(num(-1.0), &f.q, num(1.0), &mut f.r)?;
        }
        s.dot(b, b, &f.gate.reference2)?;
        let r = &f.r;
        f.gate.judge(s, |s, g| s.dot(r, r, &g.size2))?;
        // d = L / 2 and t = d + mu.
        let half = Coef {
            k: 0.5,
            s: Some(lipschitz),
        };
        s.map(Op::Div, num(2.0), half, &f.two_over)?;
        s.map(Op::Add, half, per(mu), &f.next)?;
        s.map(Op::Mul, per(&f.next), per(&f.two_over), &f.ratio)?;
        s.map(Op::Div, num(2.0), per(&f.ratio), &f.rho)?;
        s.map(Op::Div, num(1.0), per(&f.next), &f.spare)?;
        s.axpby(per(&f.spare), &f.r, num(0.0), &mut f.p)?;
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
            s.axpby(per(&self.gate.active), &self.p, num(1.0), x)?;
            // A test's round takes the residual from `x` itself, for the same one application.
            if self.gate.due_next() {
                apply(s, x, &mut self.q)?;
                s.axpbz(num(-1.0), &self.q, num(1.0), b, &mut self.r)?;
                s.dot(&self.r, &self.r, &self.next)?;
                self.gate.sized(s, &self.next, &self.spare)?;
            } else {
                apply(s, &self.p, &mut self.q)?;
                s.axpby(num(-1.0), &self.q, num(1.0), &mut self.r)?;
            }
            if !self.gate.round(s, |_, _| Ok(()))? {
                break;
            }
            let (rho, next, spare) = (&self.rho, &self.next, &self.spare);
            s.map(Op::Sub, per(&self.ratio), per(rho), next)?;
            s.map(Op::Div, num(1.0), per(next), next)?;
            s.map(Op::Mul, per(next), per(rho), spare)?;
            s.map(Op::Mul, per(next), per(&self.two_over), rho)?;
            s.axpby(per(rho), &self.r, per(spare), &mut self.p)?;
            s.map(Op::Add, per(next), num(0.0), rho)?;
        }
        Ok(())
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
    let top = s.scalars(0.0)?;
    match p.text("bound")? {
        "operator" => {
            a.bound(s, &top)?;
        }
        "power" => estimate(s, &mut a, 0, &top)?,
        other => return Err(Error::Value(format!("unknown bound {other:?}"))),
    }
    let data = (i.y, i.x_init, i.x_ref);
    normal_on(s, &mut a, data, p, &mut out[0], rec, |s, apply, b, at| {
        let from = (b, &top, rec.at(Stat::Lam));
        let Start {
            n,
            rule,
            x,
            from_zero,
        } = at;
        let mut f = Chebyshev::start(s, (n, rule), apply, from, (&*x, from_zero))?;
        f.advance(s, rule.max_iter, apply, (b, x))?;
        Ok(f.gate)
    })
}
