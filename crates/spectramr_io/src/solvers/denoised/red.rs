//! `red`: a point where `A^H (A x - y) + lam (x - D(x)) = 0`, `D` the caller's denoiser, by one of
//!
//! - `fixed_point`: `x+ = ` `cg_iter` steps of CG from `x` on `(A^H A + lam) x = A^H y + lam D(x)`.
//!   That is half-quadratic splitting with the fixed penalty `lam`: ADMM's data step without a dual;
//! - `gradient`: `x+ = x - step (A^H (A x - y) + lam (x - D(x)))`, `step = 1 / (L + lam)`.
//!
//! Test, the same for both: `||A^H (A x - y) + lam (x - D(x))|| <= tol ||A^H y||` at the `x` that was
//! denoised, one step before the iterate returned.

use super::Core;
use super::shifted::{CG_ITER, Shifted};
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::algo::fista::resolve;
use crate::solvers::algo::stop::Gate;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::{LIPSCHITZ, STOP};
use crate::solvers::methods::{Record, Stat, absolute};
use crate::solvers::ops::Operator;
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE};
use crate::solvers::space::{Op, Space, neg, num, per};

const RED: Algorithm = Algorithm {
    name: "red",
    takes: Takes::Nothing,
};

const WEIGHT: &[ParamSpec] = &[
    ParamSpec {
        name: "lam",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::Above(0.0),
        doc: "The weight of the denoiser's residual x - D(x), relative to the bound L of ||A||^2. \
              The best value depends on the denoiser and the noise.",
    },
    SCALE,
    ParamSpec {
        name: "form",
        ty: Ty::Text,
        default: Default::Text("fixed_point"),
        must: Must::OneOf(&["fixed_point", "gradient"]),
        doc: "fixed_point solves a linear system between two calls of the denoiser, so it calls it \
              less often, and is half-quadratic splitting with the fixed penalty lam; gradient applies A^H A once, and does not read cg_iter.",
    },
    CG_ITER,
    LIPSCHITZ,
];

pub static META: SolverMeta = SolverMeta {
    name: "red",
    doc: "Regularisation by denoising: a zero of A^H (A x - y) + lam (x - D(x)), D the caller's \
          denoiser. It is the gradient of 1/2 ||A x - y||^2 + lam/2 Re <x, x - D(x)> only if D is \
          locally homogeneous with a symmetric Jacobian, which few denoisers are; no objective is \
          reported.",
    citation: "Romano et al., SIAM J Imaging Sci 10:1804 (2017); Reehorst and Schniter, IEEE Trans \
               Comput Imaging 5:52 (2019)",
    family: Family::Proximal,
    algorithm: RED,
    operator: "sense_cartesian",
    regularisers: &[],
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
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[],
    linear: false,
    convergence: Convergence::None,
    exact_prox: false,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: nothing,
};

pub struct Red<S: Space> {
    gate: Gate<S>,
    x: S::Vector,
    /// The copy of `x` the caller denoises.
    v: S::Vector,
    next: S::Vector,
    /// `L + lam`.
    lip: S::Scalars,
    size: S::Scalars,
    spare: S::Scalars,
    form: Form<S>,
}

enum Form<S: Space> {
    FixedPoint(Shifted<S>),
    Gradient {
        step: S::Scalars,
        /// `step lam`.
        pull: S::Scalars,
    },
}

impl<S: Space> Red<S> {
    pub fn start(s: &S, c: &Core<S>, p: &Params, x0: &S::Vector, rec: &Record<S>) -> Result<Self> {
        let n = c.a.image_len();
        let (lam, lip) = (s.scalars(0.0)?, s.scalars(0.0)?);
        let bound = rec.at(Stat::Lipschitz);
        absolute(s, p.number("lam")?, p, bound, &lam)?;
        rec.put(s, Stat::Lam, per(&lam))?;
        s.map(Op::Add, per(bound), per(&lam), &lip)?;
        let form = if p.text("form")? == "gradient" {
            let (step, pull) = (s.scalars(0.0)?, s.scalars(0.0)?);
            s.map(Op::Div, num(1.0), per(&lip), &step)?;
            s.map(Op::Mul, per(&step), per(&lam), &pull)?;
            rec.put(s, Stat::Step, per(&step))?;
            Form::Gradient { step, pull }
        } else {
            Form::FixedPoint(Shifted::new(s, c, lam, p.count("cg_iter")?)?)
        };
        let mut f = Red {
            gate: Gate::new(s, p.rule(S::HOST)?)?,
            x: s.vector(n)?,
            v: s.vector(n)?,
            next: s.vector(n)?,
            lip,
            size: s.scalars(0.0)?,
            spare: s.scalars(0.0)?,
            form,
        };
        s.copy(x0, &mut f.x)?;
        s.dot(&c.b, &c.b, &f.gate.reference2)?;
        Ok(f)
    }

    pub fn propose(&mut self, s: &S, _: &mut Core<S>) -> Result<()> {
        s.copy(&self.x, &mut self.v)
    }

    pub fn accept(&mut self, s: &S, c: &mut Core<S>) -> Result<bool> {
        let (size, spare) = (&self.size, &self.spare);
        match &mut self.form {
            Form::Gradient { step, pull } => {
                c.a.normal(s, &self.x, &mut self.next)?;
                s.relax(step, &self.x, &c.b, &mut self.next)?;
                s.axpby(per(pull), &self.v, num(1.0), &mut self.next)?;
                s.axpby(neg(pull), &self.x, num(1.0), &mut self.next)?;
                let moved = (&self.next, &self.x);
                s.dot_diff(moved, moved, size)?;
                s.map(Op::Mul, per(size), per(&self.lip), size)?;
                s.map(Op::Mul, per(size), per(&self.lip), size)?;
            }
            Form::FixedPoint(data) => {
                // A test reads this residual.
                let exact = self.gate.due_next();
                data.aim(s, c, &self.v, &self.x, exact)?;
                s.map(Op::Add, per(data.left()), num(0.0), size)?;
                s.copy(&self.x, &mut self.next)?;
                data.solve(s, c, &mut self.next)?;
                s.dot(&self.next, &self.next, spare)?;
                self.gate.finite(s, spare)?;
            }
        }
        self.gate.sized(s, size, spare)?;
        s.hold(&self.gate.active, &self.x, &mut self.next)?;
        std::mem::swap(&mut self.x, &mut self.next);
        let (x, lip) = (&self.x, &self.lip);
        self.gate.round(s, |s, g| resolve(s, g, x, lip, size))
    }

    pub fn v(&mut self) -> &mut S::Vector {
        &mut self.v
    }

    pub fn x(&self) -> &S::Vector {
        &self.x
    }

    pub fn gate(&self) -> &Gate<S> {
        &self.gate
    }
}
