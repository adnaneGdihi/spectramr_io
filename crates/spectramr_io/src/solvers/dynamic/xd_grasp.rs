//! `xd_grasp`: `grasp` on frames sorted along two axes, such as the respiratory and the cardiac
//! phase, with a penalty along each (XD-GRASP). The caller sorts the spokes.

use super::differences::{self, Axis as Along, Differences, periodic};
use super::primal_dual::{Call, SIGMA, STOP, solve};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::lowrank::shared::MULTI_FRAME;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::noncart::sense_nufft::SenseNufft;
use crate::solvers::noncart::{NUFFT, off_grid};
use crate::solvers::params::{Default, Must, ParamSpec, Params, SCALE};
use crate::solvers::splitting::pdhg::CONDAT_VU;

const FRAMES: ArraySpec = ArraySpec::real(
    "trajectory",
    4,
    "(R, E, 2, M) per item or once for all: the samples of each of the E frames in each of the R \
     motion states, row 0 along the image's first axis, in [-pi, pi].",
)
.in_unit("rad/voxel")
.per_item();

const fn weight(name: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Number,
        default: Default::Required,
        must: Must::AtLeast(0.0),
        doc,
    }
}
const OPTIONS: &[ParamSpec] = &[
    weight(
        "lam",
        "The weight of the differences between frames, relative to the item's max |A^H y|; try \
         0.001 to 0.01.",
    ),
    weight(
        "lam_motion",
        "The weight of the differences between motion states, on the same scale.",
    ),
    SCALE,
    differences::boundary("boundary", "neumann"),
    differences::boundary("boundary_motion", "neumann"),
    SIGMA,
];

pub static META: SolverMeta = SolverMeta {
    name: "xd_grasp",
    doc: "GRASP with an extra motion axis: argmin 1/2 ||W^(1/2) (N S x - y)||^2 + \
          lam sum |x_(r,t+1) - x_(r,t)| + lam_motion sum |x_(r+1,t) - x_(r,t)|, N the unnormalised \
          NUFFT of each frame, by the primal-dual method of Condat and Vu.",
    citation: "Feng et al., Magn Reson Med 75:775 (2016); Condat, J Optim Theory Appl 158:460 (2013)",
    family: Family::PrimalDual,
    algorithm: CONDAT_VU,
    regularisers: &[differences::TEMPORAL, differences::TEMPORAL],
    tier: 2,
    sampling: Sampling::Incoherent,
    workflows: MULTI_FRAME,
    coupled: &["motion_state", "frame"],
    optional: &[Input::Weights, Input::InitialImage],
    arrays: &[FRAMES],
    params: &[OPTIONS, STOP],
    refuse,
    ..NUFFT
};

fn refuse(s: &Shape, _: &Params) -> Result<()> {
    let [states, frames] = s.axes[..] else {
        return Err(Error::Value(format!(
            "xd_grasp: needs two coupled axes, got {:?}",
            s.axes
        )));
    };
    if states < 2 || frames < 2 {
        return Err(Error::Value(format!(
            "xd_grasp: couples at least 2 motion states of 2 frames (the last leading dims of \
             kspace), got {states} of {frames}; grasp takes one axis"
        )));
    }
    match s.array("trajectory") {
        Some([_, r, e, 2, _]) if (*r, *e) == (states, frames) => Ok(()),
        got => Err(Error::Value(format!(
            "xd_grasp: trajectory must be ({states}, {frames}, 2, M) per item, one for each frame, \
             got {got:?}"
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
    let (g, states, frames) = (i.coils.grid, i.axes[0], i.axes[1]);
    let m = g.h * g.w;
    let between_frames = Along::blocks(frames, m, periodic(p, "boundary")?);
    let between_states = Along::blocks(states, frames * m, periodic(p, "boundary_motion")?);
    let off = off_grid(META.name, &i.arrays)?;
    let a = SenseNufft::new(s, i.coils, i.maps, &off, i.mask, true)?;
    let c = Call {
        y: i.y,
        x_init: i.x_init,
        plane: (g.h, g.w),
    };
    let weights = [("lam", Stat::Lam), ("lam_motion", Stat::LamSparse)];
    solve(s, a, c, p, (&mut out[0], rec), weights, |[lam, motion]| {
        Ok(vec![
            Box::new(Differences::new(lam, vec![between_frames], g.n())?),
            Box::new(Differences::new(motion, vec![between_states], g.n())?),
        ])
    })
}
