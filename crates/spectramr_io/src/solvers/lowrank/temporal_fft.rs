//! `temporal_fft`: FISTA on SENSE with the L1 norm of the x-f coefficients.

use super::Ops;
use super::shared::{FRAME, LAM, MULTI_FRAME, frames};
use super::temporal::{self, TemporalL1};
use crate::core::error::Result;
use crate::solvers::algo::fista::FISTA;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::{OPTIONS, STOP, solve};
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "temporal_fft",
    doc: "Sparsity in x-f space: argmin 1/2 ||A x - y||^2 + lam ||F x||_1, F the orthonormal DFT \
          along the frames.",
    citation: "Lustig et al., Proc ISMRM 14:2420 (2006); Jung et al., Magn Reson Med 61:103 (2009)",
    family: Family::Proximal,
    algorithm: FISTA,
    operator: "sense_cartesian",
    regularisers: &[temporal::PAIR],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "none hard",
    workflows: MULTI_FRAME,
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: FRAME,
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[LAM, OPTIONS, STOP],
    refuse: |s, _| frames("temporal_fft", s),
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    solve(s, i, p, &mut out[0], rec, |s, lam| {
        TemporalL1::new(s, lam, g.frames, (g.h, g.w))
    })
}
