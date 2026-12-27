//! `nlcg`: wavelet L1 smoothed at 0, by nonlinear conjugate gradients.
//!
//! `d = -g + max(0, <g, g - g_old> / ||g_old||^2) d` (Polak-Ribiere+) with the step of
//! [`smoothed`](super::smoothed). An iteration is one `A^H A` and two wavelet transforms, as in
//! FISTA.

use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::algo::{Algorithm, Takes};
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::l1_wavelet::{WAVELET, levels_fit};
use crate::solvers::methods::sparse::WEIGHT;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{ParamSpec, Params, stop};
use crate::solvers::priors::smoothed::{Direction, SMOOTH, descend};
use crate::solvers::reg::wavelet;
use crate::solvers::space::{Op, Space, num, per};

const NLCG: Algorithm = Algorithm {
    name: "nlcg",
    takes: Takes::AnyPair,
};
const STOP: &[ParamSpec] = &stop(200, 1e-3, 1e-6);

pub static META: SolverMeta = SolverMeta {
    name: "nlcg",
    doc: "Compressed-sensing SENSE with a smoothed L1 norm: argmin 1/2 ||A x - y||^2 + \
          lam sum sqrt(|D Psi x|^2 + eps), by Polak-Ribiere conjugate gradients with a closed-form \
          step. The paper's objective has no 1/2, so its weight is twice lam. l1_wavelet solves \
          the unsmoothed problem at the same cost per iteration.",
    citation: "Lustig et al., Magn Reson Med 58:1182 (2007); Labat and Idier, J Optim Theory Appl \
               136:43 (2008)",
    family: Family::Nonlinear,
    algorithm: NLCG,
    operator: "sense_cartesian",
    regularisers: &[wavelet::PAIR],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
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
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: false,
    draws: false,
    params: &[WEIGHT, SMOOTH, WAVELET, STOP],
    refuse: levels_fit,
};

/// `||g_old||^2` and a scratch.
struct PolakRibiere<S: Space>(S::Scalars, S::Scalars);

impl<S: Space> Direction<S> for PolakRibiere<S> {
    fn turn(
        &mut self,
        s: &S,
        (g, g2): (&S::Vector, &S::Scalars),
        old: &S::Vector,
        _: &S::Scalars,
        d: &mut S::Vector,
    ) -> Result<()> {
        let PolakRibiere(old2, part) = self;
        // beta = max(0, (||g||^2 - <g, g_old>) / ||g_old||^2), 0 in the first round.
        s.dot(g, old, part)?;
        s.map(Op::Sub, per(g2), per(part), part)?;
        s.map(Op::Div, per(part), per(old2), part)?;
        s.map(Op::Max, per(part), num(0.0), part)?;
        s.axpby(num(-1.0), g, per(part), d)?;
        s.map(Op::Add, per(g2), num(0.0), old2)
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    descend(s, i, p, out, rec, |s, _| {
        Ok(PolakRibiere(s.scalars(0.0)?, s.scalars(0.0)?))
    })
}
