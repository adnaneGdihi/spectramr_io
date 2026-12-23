//! `grasp`: temporal total variation on a series of non-Cartesian frames, each with a trajectory of
//! its own (GRASP, golden-angle radial sparse parallel MRI).

use super::differences::{self, Axis as Along, Differences, periodic};
use super::primal_dual::{Call, SIGMA, STOP, solve};
use crate::core::error::{Error, Result};
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::lowrank::shared::{FRAME, MULTI_FRAME};
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::noncart::sense_nufft::SenseNufft;
use crate::solvers::noncart::{NUFFT, off_grid};
use crate::solvers::params::Params;
use crate::solvers::splitting::pdhg::CONDAT_VU;
use crate::solvers::splitting::shared::WEIGHT;

pub const FRAMES: ArraySpec = ArraySpec::real(
    "trajectory",
    3,
    "(E, 2, M) per item or once for all: the samples of each of the E frames, row 0 along the \
     image's first axis, in [-pi, pi].",
)
.in_unit("rad/voxel")
.per_item();

pub static META: SolverMeta = SolverMeta {
    name: "grasp",
    doc: "Golden-angle radial sparse parallel MRI, or any trajectory per frame: argmin \
          1/2 ||W^(1/2) (N S x - y)||^2 + lam sum |x_(t+1) - x_t|, N the unnormalised NUFFT of each \
          frame, by the primal-dual method of Condat and Vu on the Toeplitz normal operator.",
    citation: "Feng et al., Magn Reson Med 72:707 (2014); Condat, J Optim Theory Appl 158:460 (2013)",
    family: Family::PrimalDual,
    algorithm: CONDAT_VU,
    regularisers: &[differences::TEMPORAL],
    tier: 2,
    sampling: Sampling::Incoherent,
    workflows: MULTI_FRAME,
    coupled: FRAME,
    optional: &[Input::Weights, Input::InitialImage],
    arrays: &[FRAMES],
    params: &[
        WEIGHT,
        &[differences::boundary("boundary", "neumann"), SIGMA],
        STOP,
    ],
    refuse: |s, _| one_per_frame("grasp", s),
    ..NUFFT
};

pub fn one_per_frame(method: &str, s: &Shape) -> Result<()> {
    let frames = s.coils.grid.frames;
    if frames < 2 {
        return Err(Error::Value(format!(
            "{method}: couples the frames of a series (the last leading dim of kspace), got {frames}"
        )));
    }
    match s.array("trajectory") {
        Some([_, e, 2, _]) if *e == frames => Ok(()),
        got => Err(Error::Value(format!(
            "{method}: trajectory must be ({frames}, 2, M) per item, one for each frame, got {got:?}"
        ))),
    }
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let along = Along::blocks(g.frames, g.h * g.w, periodic(p, "boundary")?);
    let off = off_grid(META.name, &i.arrays)?;
    let a = SenseNufft::new(s, i.coils, i.maps, &off, i.mask, true)?;
    let c = Call {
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
