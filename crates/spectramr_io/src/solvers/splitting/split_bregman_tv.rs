//! `split_bregman_tv`: Split Bregman TV-SENSE.

use super::super::meta::*;
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::admm::ADMM;
use super::admm_solve::{STEPS, STOP, solve};
use super::shared::WEIGHT;
use super::tv;
use super::tv_common::{TV, tv};
use crate::core::error::Result;
use crate::solvers::Backend;

pub static META: SolverMeta = SolverMeta {
    name: "split_bregman_tv",
    doc: "Split Bregman TV-SENSE: the ADMM iteration of tv_sense_admm under its other name.",
    citation: "Goldstein and Osher, SIAM J Imaging Sci 2:323 (2009); Esser, UCLA CAM report 09-31 (2009)",
    family: Family::Splitting,
    algorithm: ADMM,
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
    convergence: Convergence::Conditional,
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
    solve(s, i, p, x, rec, |_: &S, lam| tv(p, lam, (g.h, g.w), g.n()))
}
