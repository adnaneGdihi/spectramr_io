//! `pnp_admm`: ADMM for the split `z = x` with the denoiser in place of the prox:
//!
//! `x = ` `cg_iter` steps of CG on `(A^H A + rho) x = A^H y + rho (z - w)`, `z+ = D(x + w)`,
//! `w+ = w + x - z+`, `rho` the given one times the bound of `||A||^2`.
//!
//! Test: `sqrt(rho^2 ||x - z+||^2 + rho^2 ||z+ - z||^2 + inner^2) <= tol ||A^H y||`, `inner` the
//! residual CG left of the `x` system: 0 exactly at a fixed point, and every part a gradient.
//!
//! Without the dual update (half-quadratic splitting) `w = 0`, and `x - z+` is no part of the test:
//! the two differ at the fixed point.

use super::Core;
use super::shifted::{CG_ITER, Shifted};
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::algo::stop::Gate;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::{LIPSCHITZ, STOP};
use crate::solvers::methods::{Record, Stat};
use crate::solvers::ops::Operator;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::{Op, Space, num, per};
use crate::solvers::splitting::admm::ADMM;

const STEPS: &[ParamSpec] = &[
    ParamSpec {
        name: "rho",
        ty: Ty::Number,
        default: Default::Number(0.1),
        must: Must::Above(0.0),
        doc: "The penalty of the split z = x, relative to the bound of ||A||^2. A denoiser of fixed \
              strength does not know it, so unlike in ADMM it changes the result.",
    },
    CG_ITER,
    ParamSpec {
        name: "dual_update",
        ty: Ty::Bool,
        default: Default::Bool(true),
        must: Must::Any,
        doc: "False leaves the dual at 0, which is half-quadratic splitting: x and D(x) then settle \
              apart, at a compromise that depends on rho.",
    },
    LIPSCHITZ,
];

pub static META: SolverMeta = SolverMeta {
    name: "pnp_admm",
    doc: "Plug-and-play ADMM: alternates a least-squares data step, the caller's denoiser D and the \
          dual update. If D is the prox of R / rho it minimises 1/2 ||A x - y||^2 + R(x); else \
          there is no objective, and it converges only for some D. The image is the one after the \
          data step.",
    citation: "Venkatakrishnan et al., IEEE GlobalSIP 945 (2013)",
    family: Family::Splitting,
    algorithm: ADMM,
    operator: "sense_cartesian",
    regularisers: &[],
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
    voxelwise: false,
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
    params: &[STEPS, STOP],
    refuse: nothing,
};

pub struct PnpAdmm<S: Space> {
    gate: Gate<S>,
    data: Shifted<S>,
    x: S::Vector,
    previous: S::Vector,
    z: S::Vector,
    w: S::Vector,
    /// The image to denoise, then `z+`.
    v: S::Vector,
    size: S::Scalars,
    part: S::Scalars,
    dual: bool,
}

impl<S: Space> PnpAdmm<S> {
    /// From `z = x0` and a zero dual.
    pub fn start(s: &S, c: &Core<S>, p: &Params, x0: &S::Vector, rec: &Record<S>) -> Result<Self> {
        let n = c.a.image_len();
        let (lip, rho) = (rec.at(Stat::Lipschitz), s.scalars(0.0)?);
        s.map(Op::Mul, per(lip), num(p.number("rho")?), &rho)?;
        rec.put(s, Stat::Rho, per(&rho))?;
        let mut f = PnpAdmm {
            gate: Gate::new(s, p.rule(S::HOST)?)?,
            data: Shifted::new(s, c, rho, p.count("cg_iter")?)?,
            x: s.vector(n)?,
            previous: s.vector(n)?,
            z: s.vector(n)?,
            w: s.vector(n)?,
            v: s.vector(n)?,
            size: s.scalars(0.0)?,
            part: s.scalars(0.0)?,
            dual: p.flag("dual_update")?,
        };
        s.copy(x0, &mut f.x)?;
        s.copy(x0, &mut f.z)?;
        s.dot(&c.b, &c.b, &f.gate.reference2)?;
        Ok(f)
    }

    /// `x` and then `v = x + w`.
    pub fn propose(&mut self, s: &S, c: &mut Core<S>) -> Result<()> {
        s.copy(&self.x, &mut self.previous)?;
        s.copy(&self.z, &mut self.v)?;
        s.axpby(num(-1.0), &self.w, num(1.0), &mut self.v)?;
        self.data.aim(s, c, &self.v, &self.x, false)?;
        self.data.solve(s, c, &mut self.x)?;
        if self.gate.due_next() {
            self.data.measure(s, c, &self.x)?;
        }
        s.dot(&self.x, &self.x, &self.size)?;
        self.gate.finite(s, &self.size)?;
        s.hold(&self.gate.active, &self.previous, &mut self.x)?;
        s.copy(&self.x, &mut self.v)?;
        s.axpby(num(1.0), &self.w, num(1.0), &mut self.v)
    }

    /// `z` and `w` from the denoised `v`.
    pub fn accept(&mut self, s: &S, _: &mut Core<S>) -> Result<bool> {
        let (size, part, rho) = (&self.size, &self.part, self.data.rho());
        s.dot_diff((&self.v, &self.z), (&self.v, &self.z), size)?;
        if self.dual {
            s.dot_diff((&self.x, &self.v), (&self.x, &self.v), part)?;
            s.map(Op::Add, per(part), per(size), size)?;
        }
        s.map(Op::Mul, per(size), per(rho), size)?;
        s.map(Op::Mul, per(size), per(rho), size)?;
        s.map(Op::Add, per(size), per(self.data.left()), size)?;
        self.gate.sized(s, size, part)?;
        if self.dual {
            s.axpby(num(1.0), &self.x, num(1.0), &mut self.w)?;
            s.axpby(num(-1.0), &self.v, num(1.0), &mut self.w)?;
        }
        std::mem::swap(&mut self.z, &mut self.v);
        self.gate.round(s, |_, _| Ok(()))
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
