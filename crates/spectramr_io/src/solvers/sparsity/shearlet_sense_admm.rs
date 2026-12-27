//! `shearlet_sense_admm`: SENSE with the l1 norm of compactly supported shearlet coefficients.

use super::frame::{self, FRAME, frame, levels_fit};
use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;
use crate::solvers::splitting::admm::ADMM;
use crate::solvers::splitting::admm_solve::{STEPS, STOP, solve};
use crate::solvers::splitting::shared::WEIGHT;

pub static META: SolverMeta = SolverMeta {
    name: "shearlet_sense_admm",
    doc: "Shearlet SENSE: argmin 1/2 ||A x - y||^2 + lam ||W K x||_1, K a system of compactly \
          supported shearlets (edges by scale and direction) and W the norm of each filter, by \
          ADMM, the x update by a few warm-started CG steps.",
    citation: "Kutyniok, Lim and Reisenhofer, ACM Trans Math Softw 42:5 (2016); Lim, IEEE Trans \
          Image Process 19:1166 (2010); Boyd et al., Found Trends Mach Learn 3:1 (2011)",
    family: Family::Splitting,
    algorithm: ADMM,
    operator: "sense_cartesian",
    regularisers: &[frame::SHEARLET],
    tier: 2,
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
    convergence: Convergence::Conditional,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, FRAME, STEPS, STOP],
    refuse: |s, p| levels_fit("shearlet_sense_admm", s, p),
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, g) = (&mut out[0], i.coils.grid);
    solve(s, i, p, x, rec, |s: &S, lam| frame(s, p, lam, g, true))
}
