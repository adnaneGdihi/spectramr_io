//! `tv_sense_admm`: Total-variation SENSE by ADMM.

use super::super::meta::*;
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::admm::ADMM;
use super::admm_solve::{STEPS, STOP, VARIANTS, solve};
use super::shared::WEIGHT;
use super::tv;
use super::tv_common::{TV, tv};
use crate::core::error::{Error, Result};
use crate::solvers::Backend;

pub static META: SolverMeta = SolverMeta {
    name: "tv_sense_admm",
    doc: "Total-variation SENSE by ADMM: argmin 1/2 ||A x - y||^2 + lam TV(x), the x update by a few warm-started CG steps. relaxation and data_rho make it Douglas-Rachford on the dual and SDMM.",
    citation: "Boyd et al., Found Trends Mach Learn 3:1 (2011); Gabay and Mercier, Comput Math Appl 2:17 (1976); Eckstein and Bertsekas, Math Program 55:293 (1992); Combettes and Pesquet, Fixed-Point Algorithms for Inverse Problems, 185 (2011)",
    family: Family::Splitting,
    algorithm: ADMM,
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
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[],
    linear: false,
    convergence: Convergence::Conditional,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, TV, STEPS, VARIANTS, STOP],
    refuse: |_, p| match p.number("relaxation")? {
        v if v < 2.0 => Ok(()),
        v => Err(Error::Value(format!(
            "tv_sense_admm: relaxation must be below 2, got {v}"
        ))),
    },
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
