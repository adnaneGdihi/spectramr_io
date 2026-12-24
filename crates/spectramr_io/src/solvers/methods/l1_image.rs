//! `l1_image`: FISTA on SENSE with the L1 norm of the image.

use super::super::algo::fista::FISTA;
use super::super::measure::INCOHERENCE;
use super::super::meta::*;
use super::super::params::Params;
use super::super::reg::l1::{self, L1};
use super::super::space::Space;
use super::sparse::{ELASTIC, OPTIONS, STOP, WEIGHT, elastic, solve};
use super::{Inputs, Record};
use crate::core::error::Result;

pub static META: SolverMeta = SolverMeta {
    name: "l1_image",
    doc: "SENSE with an image that is itself sparse (angiography): argmin 1/2 ||A x - y||^2 + \
          lam ||x||_1 + mu/2 ||x||^2.",
    citation: "Lustig et al., Magn Reson Med 58:1182 (2007); Beck and Teboulle, SIAM J Imaging \
               Sci 2:183 (2009)",
    family: Family::Proximal,
    algorithm: FISTA,
    operator: "sense_cartesian",
    regularisers: &[l1::PAIR],
    tier: 1,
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
    convergence: Convergence::Convex,
    exact_prox: true,
    draws: false,
    params: &[WEIGHT, ELASTIC, OPTIONS, STOP],
    refuse: nothing,
};

pub fn run<S: Space>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let g = i.coils.grid;
    solve(s, i, p, x, rec, |s, lam| {
        elastic(s, p, rec, L1::new(s, lam, (g.h, g.w), g.n())?)
    })
}
