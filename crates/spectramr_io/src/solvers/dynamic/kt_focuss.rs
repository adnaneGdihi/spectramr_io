//! `kt_focuss`: reweighted least squares (FOCUSS) on SENSE, the weights those of the x-f coefficients.

use super::Ops;
use super::irls::{IRLS, STOP, WEIGHT, power, powers, solve};
use crate::core::error::Result;
use crate::solvers::lowrank::shared::{FRAME, MULTI_FRAME, frames};
use crate::solvers::lowrank::temporal::Frames;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "kt_focuss",
    doc: "Sparsity in x-f space by reweighted least squares: 1/2 ||A x - y||^2 + lam / (2 - 2p) \
          sum |F (x - x_ref)|^(2 - 2p), F the orthonormal DFT along the frames. A temporal mean as \
          x_ref leaves only the motion to be sparse; coefficients that are 0 in \
          x_init - x_ref start from those of one gradient step from x_ref.",
    citation: "Jung et al., Phys Med Biol 52:3201 (2007); Jung et al., Magn Reson Med 61:103 (2009)",
    family: Family::Proximal,
    algorithm: IRLS,
    operator: "sense_cartesian",
    regularisers: &[powers("temporal_fft")],
    tier: 3,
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
    refuse: |s, p| {
        frames("kt_focuss", s)?;
        power("kt_focuss", p)
    },
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let f = Frames::new(s, g.frames, (g.h, g.w))?;
    solve(s, i, p, &mut out[0], rec, Some(f))
}
