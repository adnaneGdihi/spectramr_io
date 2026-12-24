//! `irls`: reweighted least squares (FOCUSS) on SENSE, the weights those of the image.

use super::Ops;
use super::irls::{IRLS, STOP, WEIGHT, power, powers, solve};
use crate::core::error::Result;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "irls",
    doc: "SENSE with a sparse image by reweighted least squares: 1/2 ||A x - y||^2 + lam / (2 - 2p) \
          sum |x|^(2 - 2p), an L1 norm at p = 0.5. Pixels where x_init \
          equals x_ref start from one gradient step from x_ref. Limit: on one undersampled image \
          the minimum is flat, so it reaches l1_image's objective with another image (one test problem: 3e-4 in \
          the objective, 51 % in the image).",
    citation: "Gorodnitsky and Rao, IEEE Trans Signal Process 45:600 (1997)",
    family: Family::Proximal,
    algorithm: IRLS,
    operator: "sense_cartesian",
    regularisers: &[powers("identity")],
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
    optional: &[
        Input::Weights,
        Input::InitialImage,
        Input::ReferenceImage,
        Input::Adjoint,
    ],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::None,
    exact_prox: false,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: |_, p| power("irls", p),
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    solve(s, i, p, &mut out[0], rec, None)
}
