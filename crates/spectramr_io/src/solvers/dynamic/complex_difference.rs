//! `complex_difference`: the difference between velocity encodings is sparse, since static tissue
//! cancels in it (Kwak 2013).

use super::differences::{self, Axis as Along, Differences};
use super::primal_dual::{SIGMA, STOP, solve};
use crate::core::error::{Error, Result};
use crate::solvers::Backend;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::Start;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::ops::sense::Sense;
use crate::solvers::params::Params;
use crate::solvers::splitting::pdhg::CONDAT_VU;
use crate::solvers::splitting::shared::WEIGHT;

pub static META: SolverMeta = SolverMeta {
    name: "complex_difference",
    doc: "Phase-contrast SENSE with a sparse complex difference: argmin 1/2 ||A x - y||^2 + \
          lam sum |x_(v+1) - x_v| over consecutive velocity encodings, by the primal-dual method \
          of Condat and Vu. The phases stay those of the images: pc_velocity reads them. Only the \
          differences are regularised, where Kwak et al. also make each image sparse, so the \
          encodings must sample different lines.",
    citation: "Kwak et al., Magn Reson Med 70:851 (2013); Condat, J Optim Theory Appl 158:460 (2013)",
    family: Family::PrimalDual,
    algorithm: CONDAT_VU,
    operator: "sense_cartesian",
    regularisers: &[differences::TEMPORAL],
    tier: 2,
    input_domain: Domain::Kspace,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Incoherent,
    accel_limit: "what the lines of all encodings together resolve with the coils: the image they \
                  share has no penalty",
    workflows: &[Workflow::Flow],
    task: Task::Reconstruction,
    signal_model: None,
    needs_phase: PhaseNeed::Complex,
    magnitude_when: None,
    voxelwise: false,
    blank_items: false,
    coupled: &["velocity_encoding"],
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
    params: &[WEIGHT, &[SIGMA], STOP],
    refuse: |s, _| match s.coils.grid.frames {
        0 | 1 => Err(Error::Value(
            "complex_difference: needs at least two velocity encodings (the last leading dim of \
             kspace)"
                .into(),
        )),
        _ => Ok(()),
    },
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let along = Along::blocks(g.frames, g.h * g.w, false);
    let a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let c = Start {
        y: i.y,
        x_init: i.x_init,
        plane: (g.h, g.w),
    };
    solve(
        s,
        a,
        c,
        p,
        (&mut out[0], rec),
        [("lam", Stat::Lam)],
        |[lam]| Ok(vec![Box::new(Differences::new(lam, vec![along], g.n())?)]),
    )
}
