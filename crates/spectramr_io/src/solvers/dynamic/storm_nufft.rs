//! `storm_nufft`: `storm` on a series off the grid, a trajectory per frame.

use super::grasp::{self, FRAMES};
use super::storm::{CITATION, GRAPH, LAPLACIAN, STOP, WEIGHT, graph, refuse, solve};
use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::algo::cg::CG;
use crate::solvers::lowrank::shared::{FRAME, MULTI_FRAME};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::noncart::sense_nufft::SenseNufft;
use crate::solvers::noncart::{NUFFT, off_grid};
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "storm_nufft",
    doc: "storm on non-Cartesian frames, each with a trajectory of its own: argmin \
          1/2 ||W^(1/2) (N S x - y)||^2 + lam/2 sum_ij L_ij <x_i, x_j>, on the Toeplitz normal \
          operator.",
    citation: CITATION,
    family: Family::LinearLs,
    algorithm: CG,
    regularisers: &[GRAPH],
    tier: 3,
    workflows: MULTI_FRAME,
    coupled: FRAME,
    optional: &[Input::Weights, Input::InitialImage],
    arrays: &[FRAMES, LAPLACIAN],
    linear: true,
    convergence: Convergence::LinearSystem,
    params: &[WEIGHT, STOP],
    refuse: |s, _| {
        grasp::one_per_frame("storm_nufft", s)?;
        refuse("storm_nufft", s)
    },
    ..NUFFT
};

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let off = off_grid(META.name, &i.arrays)?;
    let a = SenseNufft::new(s, i.coils, i.maps, &off, i.mask, true)?;
    let graph = graph(META.name, &i.arrays)?;
    let to = (&mut out[0], rec);
    solve(s, a, (i.y, i.x_init), graph, i.coils.grid, p, to)
}
