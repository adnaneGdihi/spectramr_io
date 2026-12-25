//! `shearlet_sense_pdhg`: SENSE with the l1 norm of compactly supported shearlet coefficients.

use super::frame::{self, FRAME, frame, levels_fit};
use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;
use crate::solvers::splitting::pdhg::PDHG;
use crate::solvers::splitting::primal_dual::{STEPS, STOP, solve};
use crate::solvers::splitting::shared::WEIGHT;

pub static META: SolverMeta = SolverMeta {
    name: "shearlet_sense_pdhg",
    doc: "Shearlet SENSE: argmin 1/2 ||A x - y||^2 + lam ||W K x||_1, K a system of compactly \
          supported shearlets (edges by scale and direction) and W the norm of each filter, by \
          primal-dual hybrid gradient (no inner solve).",
    citation: "Kutyniok, Lim and Reisenhofer, ACM Trans Math Softw 42:5 (2016); Lim, IEEE Trans \
          Image Process 19:1166 (2010); Chambolle and Pock, J Math Imaging Vis 40:120 (2011)",
    family: Family::PrimalDual,
    algorithm: PDHG,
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
    optional: &[Input::Weights, Input::InitialImage],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, FRAME, STEPS, STOP],
    refuse: |s, p| levels_fit("shearlet_sense_pdhg", s, p),
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (x, g) = (&mut out[0], i.coils.grid);
    let make = |s: &S, lam| frame(s, p, lam, g, true);
    solve(s, i, p, x, rec, (false, make))
}
