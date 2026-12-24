//! `nuclear`: FISTA on SENSE with the nuclear norm of the Casorati matrix (pixels by frames).

use super::Ops;
use super::reg::{self, LowRank};
use super::shared::{FRAME, MULTI_FRAME, NUCLEAR_LAM, frames};
use super::tiles::Tiling;
use crate::core::error::Result;
use crate::solvers::algo::fista::FISTA;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::{OPTIONS, STOP, solve};
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "nuclear",
    doc: "Globally low-rank reconstruction across frames: argmin 1/2 ||A x - y||^2 + lam ||C(x)||_*, \
          C(x) the pixels-by-frames matrix of the image series.",
    citation: "Liang, ISBI (2007); Cai, Candes and Shen, SIAM J Optim 20:1956 (2010)",
    family: Family::Proximal,
    algorithm: FISTA,
    operator: "sense_cartesian",
    regularisers: &[reg::PAIR],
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
    params: &[NUCLEAR_LAM, OPTIONS, STOP],
    refuse: |s, _| frames("nuclear", s),
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let g = i.coils.grid;
    let tiles = Tiling::new(g.frames, (g.h, g.w), (g.h, g.w));
    solve(s, i, p, x, rec, |s, lam| LowRank::new(s, lam, tiles, None))
}
