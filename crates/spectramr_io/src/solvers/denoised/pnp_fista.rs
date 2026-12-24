//! `pnp_fista`: the proximal gradient method with the denoiser in place of the prox.

use super::Core;
use crate::core::error::Result;
use crate::solvers::algo::fista::{FISTA, Fista, Options};
use crate::solvers::algo::stop::Gate;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::{OPTIONS, STOP};
use crate::solvers::methods::{Record, Stat};
use crate::solvers::ops::Operator;
use crate::solvers::params::Params;
use crate::solvers::space::{Op, Space, num, per};

pub static META: SolverMeta = SolverMeta {
    name: "pnp_fista",
    doc: "Plug-and-play proximal gradient: x = D(z - step A^H (A z - y)) with Nesterov's momentum, \
          D the caller's denoiser. If D is the prox of step R it minimises 1/2 ||A x - y||^2 + R(x); \
          else there is no objective, and it converges only for some D (without momentum, an \
          averaged one).",
    citation: "Kamilov et al., IEEE Signal Process Lett 24:1872 (2017); Venkatakrishnan et al., \
               IEEE GlobalSIP 945 (2013)",
    family: Family::Proximal,
    algorithm: FISTA,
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
    params: &[OPTIONS, STOP],
    refuse: nothing,
};

pub struct PnpFista<S: Space> {
    f: Fista<S>,
    step: S::Scalars,
}

impl<S: Space> PnpFista<S> {
    pub fn start(s: &S, c: &Core<S>, p: &Params, x0: &S::Vector, rec: &Record<S>) -> Result<Self> {
        let (lip, step) = (rec.at(Stat::Lipschitz), s.scalars(0.0)?);
        s.map(Op::Div, num(1.0), per(lip), &step)?;
        rec.put(s, Stat::Step, per(&step))?;
        let o = Options {
            rule: p.rule(S::HOST)?,
            momentum: p.text("momentum")? == "nesterov",
            restart: p.text("restart")? == "gradient",
        };
        let f = Fista::start(s, c.a.image_len(), o, &c.b, &step, x0)?;
        Ok(PnpFista { f, step })
    }

    pub fn propose(&mut self, s: &S, c: &mut Core<S>) -> Result<()> {
        self.f.gradient(s, &mut c.a, &c.b, &self.step)
    }

    pub fn accept(&mut self, s: &S, _: &mut Core<S>) -> Result<bool> {
        self.f.accept(s)
    }

    pub fn v(&mut self) -> &mut S::Vector {
        &mut self.f.v
    }

    pub fn x(&self) -> &S::Vector {
        &self.f.x
    }

    pub fn gate(&self) -> &Gate<S> {
        &self.f.gate
    }
}
