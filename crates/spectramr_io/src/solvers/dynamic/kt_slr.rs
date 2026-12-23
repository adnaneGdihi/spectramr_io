//! `kt_slr`: a low-rank series with sparse gradients in space and time, k-t SLR with the nuclear
//! norm (`p = 1`), which is convex.

use super::differences::{self, Axis as Along, Differences, periodic};
use super::primal_dual::{Call, SIGMA, STOP, solve};
use crate::core::error::Result;
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::lowrank::reg::{self, LowRank};
use crate::solvers::lowrank::shared::{FRAME, MULTI_FRAME, frames};
use crate::solvers::lowrank::tiles::Tiling;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::ops::sense::Sense;
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE};
use crate::solvers::splitting::Along as Side;
use crate::solvers::splitting::moreau::Moreau;
use crate::solvers::splitting::pdhg::CONDAT_VU;

const OPTIONS: &[ParamSpec] = &[
    ParamSpec {
        name: "lam_low_rank",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The weight of ||C(x)||_*, relative to the item's max |A^H y|; try 0.1 to 1.",
    },
    ParamSpec {
        name: "lam_sparse",
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc: "The weight of the total variation, relative to the item's max |A^H y|; try 0.001 to \
              0.01.",
    },
    SCALE,
    ParamSpec {
        name: "temporal_weight",
        ty: Ty::Number,
        default: Default::Number(1.0),
        must: Must::AtLeast(0.0),
        doc: "The weight of |D_t x|^2 against |D_h x|^2 and |D_w x|^2 under the root.",
    },
    differences::boundary("boundary", "neumann"),
    SIGMA,
];

pub static META: SolverMeta = SolverMeta {
    name: "kt_slr",
    doc: "k-t SLR with p = 1: argmin 1/2 ||A x - y||^2 + lam_low_rank ||C(x)||_* + lam_sparse \
          sum sqrt(|D_h x|^2 + |D_w x|^2 + temporal_weight |D_t x|^2), by the primal-dual method \
          of Condat and Vu.",
    citation: "Lingala et al., IEEE Trans Med Imaging 30:1042 (2011); Condat, J Optim Theory Appl \
               158:460 (2013)",
    family: Family::PrimalDual,
    algorithm: CONDAT_VU,
    operator: "sense_cartesian",
    regularisers: &[reg::PAIR, differences::SPATIOTEMPORAL],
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
    voxelwise: false,
    coupled: FRAME,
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
    params: &[OPTIONS, STOP],
    refuse: |s, _| frames("kt_slr", s),
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let (plane, cyclic) = ((g.h, g.w), periodic(p, "boundary")?);
    let axes = vec![
        Along::side(plane, Side::H, cyclic),
        Along::side(plane, Side::W, cyclic),
        Along::blocks(g.frames, g.h * g.w, cyclic).weighted(p.number("temporal_weight")?.sqrt()),
    ];
    let tiles = Tiling::new(g.frames, plane, plane);
    let a = Sense::new(s, i.coils, i.maps, i.mask)?;
    let c = Call {
        y: i.y,
        x_init: i.x_init,
        plane: (g.h, g.w),
    };
    let weights = [("lam_low_rank", Stat::Lam), ("lam_sparse", Stat::LamSparse)];
    solve(s, a, c, p, (&mut out[0], rec), weights, |[rank, sparse]| {
        let rank = LowRank::new(s, rank, tiles, None)?;
        Ok(vec![
            Box::new(Moreau::new(s, rank, g.n())?),
            Box::new(Differences::new(sparse, axes, g.n())?),
        ])
    })
}
