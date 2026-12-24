//! `condat_vu_tv`: Total-variation SENSE by the Condat-Vu iteration.

use super::super::meta::*;
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::pdhg::CONDAT_VU;
use super::primal_dual::{STEPS, STOP, solve};
use super::shared::WEIGHT;
use super::tv;
use super::tv_common::{TV, tv};
use crate::core::error::Result;
use crate::solvers::Backend;

pub static META: SolverMeta = SolverMeta {
    name: "condat_vu_tv",
    doc: "Total-variation SENSE by the Condat-Vu iteration: the data term by its gradient, so one application of A^H A per iteration and no dual in k-space.",
    citation: "Condat, J Optim Theory Appl 158:460 (2013); Vu, Adv Comput Math 38:667 (2013)",
    family: Family::PrimalDual,
    algorithm: CONDAT_VU,
    operator: "sense_cartesian",
    regularisers: &[tv::PAIR],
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
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, TV, STEPS, STOP],
    refuse: nothing,
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let g = i.coils.grid;
    let make = |_: &S, lam| tv(p, lam, (g.h, g.w), g.n());
    solve(s, i, p, x, rec, (true, make))
}
