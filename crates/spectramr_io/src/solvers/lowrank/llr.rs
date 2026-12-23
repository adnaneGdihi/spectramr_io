//! `llr`: FISTA on SENSE with the nuclear norm of every block of the Casorati matrix, the block
//! tiling shifted at random each iteration.

use super::Ops;
use super::reg::{self, LowRank};
use super::shared::{FRAME, LAM, MULTI_FRAME, frames};
use super::tiles::Tiling;
use crate::core::error::{Error, Result};
use crate::rng::seed::{Item, derive_seed};
use crate::sample::args::Ty;
use crate::solvers::algo::fista::FISTA;
use crate::solvers::measure::INCOHERENCE;
use crate::solvers::meta::*;
use crate::solvers::methods::sparse::{OPTIONS, STOP, solve};
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::{Default, Must, ParamSpec, Params};

pub const BLOCKS: &[ParamSpec] = &[
    ParamSpec {
        name: "block",
        ty: Ty::Int,
        default: Default::Int(8),
        must: Must::AtLeast(1.0),
        doc: "Side of the square blocks, cut down to the plane.",
    },
    ParamSpec {
        name: "shift",
        ty: Ty::Text,
        default: Default::Text("random"),
        must: Must::OneOf(&["random", "fixed"]),
        doc: "random draws a tiling shift per iteration (needs seed); fixed keeps (0, 0), a \
              convex objective with blocking artefacts. With random shifts the objective \
              changes every iteration, so tol only means something with fixed.",
    },
    ParamSpec {
        name: "seed",
        ty: Ty::Maybe(&Ty::Int),
        default: Default::None,
        must: Must::AtLeast(0.0),
        doc: "The root the random shifts derive from; every item draws the same ones.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "llr",
    doc: "Locally low-rank reconstruction across frames: argmin 1/2 ||A x - y||^2 + \
          lam sum_b ||C_b(x)||_*, C_b the pixels-by-frames matrix of block b. The reported \
          objective is on the unshifted tiling.",
    citation: "Trzasko and Manduca, Proc ISMRM 19:4371 (2011); Zhang et al., Magn Reson Med \
               73:655 (2015)",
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
    voxelwise: false,
    coupled: FRAME,
    map_sets: Axis::One,
    required: &[Input::Mask, Input::Maps],
    optional: &[Input::Weights, Input::InitialImage, Input::Adjoint],
    arrays: &[],
    outputs: &[IMAGE],
    quality: &[INCOHERENCE],
    linear: false,
    convergence: Convergence::Conditional,
    exact_prox: true,
    draws: true,
    params: &[LAM, BLOCKS, OPTIONS, STOP],
    refuse: |s, p| {
        frames("llr", s)?;
        seeded("llr", p)
    },
};

pub fn seeded(method: &str, p: &Params) -> Result<()> {
    if p.text("shift")? == "random" && p.integer("seed")?.is_none() {
        return Err(Error::Value(format!(
            "{method}: shift=\"random\" requires seed"
        )));
    }
    Ok(())
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let x = &mut out[0];
    let (g, b) = (i.coils.grid, p.count("block")?);
    let tiles = Tiling::new(g.frames, (g.h, g.w), (b, b));
    let seed = match (p.text("shift")?, p.integer("seed")?) {
        ("random", Some(root)) => Some(derive_seed(
            Item::Int(root.into()),
            "solvers:llr:shift",
            &[],
        )?),
        _ => None,
    };
    solve(s, i, p, x, rec, |s, lam| LowRank::new(s, lam, tiles, seed))
}
