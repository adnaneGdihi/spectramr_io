//! `tv_sense_pdhg`: Total-variation SENSE.

use super::super::meta::*;
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::pdhg::PDHG;
use super::primal_dual::{STEPS, STOP, solve};
use super::shared::WEIGHT;
use super::tv;
use super::tv_common::{TV, tv};
use crate::core::error::Result;
use crate::solvers::Backend;

pub static META: SolverMeta = SolverMeta {
    name: "tv_sense_pdhg",
    doc: "Total-variation SENSE: argmin 1/2 ||A x - y||^2 + lam TV(x), by primal-dual hybrid gradient (no inner solve).",
    citation: "Chambolle and Pock, J Math Imaging Vis 40:120 (2011); Block et al., Magn Reson Med 57:1086 (2007)",
    family: Family::PrimalDual,
    algorithm: PDHG,
    operator: "sense_cartesian",
    regularisers: &[tv::PAIR],
    tier: 1,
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
    optional: &[Input::Weights, Input::InitialImage],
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
    solve(s, i, p, x, rec, (false, make))
}
