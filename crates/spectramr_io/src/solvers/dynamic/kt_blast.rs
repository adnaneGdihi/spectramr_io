//! `kt_blast`: SENSE with a Gaussian prior in x-f space whose variances are those of training
//! data (k-t BLAST with one coil, k-t SENSE with more).

use super::Ops;
use super::along::Along;
use super::lattice::KT_LATTICE;
use super::trained::{STOP, TRAINING, WEIGHT, solve};
use crate::core::error::Result;
use crate::solvers::algo::cg::CG;
use crate::solvers::lowrank::shared::{FRAME, MULTI_FRAME, frames};
use crate::solvers::lowrank::temporal::Frames;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;
use crate::solvers::reg::Pair;

const PRIOR: Pair = Pair {
    g: "weighted_squared_l2",
    transform: "temporal_fft",
    exact_prox: true,
    quadratic: true,
};
pub static META: SolverMeta = SolverMeta {
    name: "kt_blast",
    doc: "k-t BLAST / k-t SENSE: argmin 1/2 ||A x - y||^2 + mu/2 ||F (x - x_ref) / s||^2, F the \
          orthonormal DFT along the frames and s = |F (training - x_ref)|. A coefficient the \
          training data lack stays that of x_ref.",
    citation: "Tsao et al., Magn Reson Med 50:1031 (2003)",
    family: Family::LinearLs,
    algorithm: CG,
    operator: "sense_cartesian",
    regularisers: &[PRIOR],
    tier: 3,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Lattice,
    accel_limit: "none hard; where the coils alone resolve the aliases the prior only adds bias",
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
    optional: &[Input::Weights, Input::ReferenceImage, Input::Adjoint],
    arrays: &[TRAINING],
    outputs: &[IMAGE],
    quality: &[KT_LATTICE],
    linear: true,
    convergence: Convergence::LinearSystem,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, STOP],
    refuse: |s, _| frames("kt_blast", s),
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let dft = |s: &S, _: &S::Vector| Ok(Along::Dft(Frames::new(s, g.frames, (g.h, g.w))?));
    solve("kt_blast", s, i, p, out, rec, dft)
}
